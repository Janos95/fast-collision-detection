#include <vulkan/vulkan.h>
#include "fcd_core.h"
#include "oracle.hpp"
#include "scenes.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

using namespace fcd_bench;

constexpr uint32_t invalidId = UINT32_MAX;

void check(VkResult result, const char* operation) {
    if (result != VK_SUCCESS)
        throw std::runtime_error(std::string(operation) + ": VkResult " + std::to_string(result));
}

template<typename T>
void read(std::istream& stream, T* data, size_t count) {
    if (count && !stream.read(reinterpret_cast<char*>(data), count * sizeof(T)))
        throw std::runtime_error("truncated frame stream");
}

template<typename T>
void write(std::ostream& stream, const T* data, size_t count) {
    if (count && !stream.write(reinterpret_cast<const char*>(data), count * sizeof(T)))
        throw std::runtime_error("cannot write pair stream");
}

struct Step {
    uint32_t positions, adjacency, level;
    float radius2;
    uint32_t workOffset;
};
static_assert(sizeof(Step) == 20);

struct Tree {
    uint32_t primitives, primitiveCount, queryCount, results, warm, order;
    uint32_t root, bounds, scratchA, scratchB, idMasks, counter;
    std::array<uint32_t, 8> offsets;
};
static_assert(sizeof(Tree) == 80);

struct Scene {
    std::string name;
    uint32_t vertices, faces, edges, steps;
    float radius;
    std::vector<float> rest, frames;
    std::vector<uint32_t> faceIds, edgeIds;

    Scene(const Scenario& sc, const fcd::CollisionMesh& mesh, const std::vector<std::vector<float>>& frameVecs)
        : name(sc.name),
          vertices(mesh.vertexCount),
          faces(mesh.faceCount),
          edges(mesh.edgeCount),
          steps(static_cast<uint32_t>(sc.steps)),
          radius(sc.queryRadius),
          rest(sc.restPos),
          faceIds(mesh.faces),
          edgeIds(mesh.edges) {
        frames.reserve(rest.size() * steps);
        for (const auto& f : frameVecs) frames.insert(frames.end(), f.begin(), f.end());
    }

    explicit Scene(std::istream& stream) {
        uint32_t length;
        read(stream, &length, 1);
        if (!length || length > 4096) throw std::runtime_error("invalid scene name length");
        name.resize(length);
        read(stream, name.data(), length);
        std::array<uint32_t, 4> counts;
        read(stream, counts.data(), counts.size());
        vertices = counts[0]; faces = counts[1]; edges = counts[2]; steps = counts[3];
        read(stream, &radius, 1);
        if (!vertices || !steps || !std::isfinite(radius) || radius <= 0.0f)
            throw std::runtime_error("invalid scene dimensions or radius");
        rest.resize(size_t(vertices) * 3);
        faceIds.resize(size_t(faces) * 3);
        edgeIds.resize(size_t(edges) * 2);
        if (rest.size() > UINT32_MAX / steps) throw std::runtime_error("frame stream exceeds address range");
        frames.resize(rest.size() * steps);
        read(stream, rest.data(), rest.size());
        read(stream, faceIds.data(), faceIds.size());
        read(stream, edgeIds.data(), edgeIds.size());
        read(stream, frames.data(), frames.size());
    }
};

struct Vulkan {
    VkInstance instance{};
    VkPhysicalDevice physical{};
    VkPhysicalDeviceProperties properties{};
    VkDevice device{};
    VkQueue queue{};
    VkCommandPool pool{};
    VkCommandBuffer cmd{};
    VkFence fence{};
    VkDescriptorSetLayout descriptors{};
    VkDescriptorPool descriptorPool{};
    VkDescriptorSet descriptor{};
    VkPipelineLayout layout{};
    VkPipeline refit{}, query{}, edgeQuery{}, pureQuery{}, pureEdgeQuery{};
    uint32_t querySize = 64;
    VkQueryPool timestamps{};
    uint32_t timestampBits{};
    bool subgroupEmit{}, subgroupVote{}, forceWave32{}, fullSubgroups{};

    ~Vulkan() {
        if (device) {
            vkDeviceWaitIdle(device);
            vkDestroyQueryPool(device, timestamps, nullptr);
            vkDestroyPipeline(device, pureEdgeQuery, nullptr);
            vkDestroyPipeline(device, pureQuery, nullptr);
            vkDestroyPipeline(device, edgeQuery, nullptr);
            vkDestroyPipeline(device, query, nullptr);
            vkDestroyPipeline(device, refit, nullptr);
            vkDestroyPipelineLayout(device, layout, nullptr);
            vkDestroyDescriptorPool(device, descriptorPool, nullptr);
            vkDestroyDescriptorSetLayout(device, descriptors, nullptr);
            vkDestroyFence(device, fence, nullptr);
            vkDestroyCommandPool(device, pool, nullptr);
            vkDestroyDevice(device, nullptr);
        }
        if (instance) vkDestroyInstance(instance, nullptr);
    }

    VkPipeline makePipeline(const std::string& path, const VkSpecializationInfo* constants = nullptr) {
        std::ifstream stream(path, std::ios::binary | std::ios::ate);
        const auto bytes = stream.tellg();
        if (bytes <= 0 || bytes % 4) throw std::runtime_error("invalid SPIR-V: " + path);
        stream.seekg(0);
        std::vector<uint32_t> code(static_cast<size_t>(bytes) / 4);
        read(stream, code.data(), code.size());
        VkShaderModuleCreateInfo moduleInfo{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        moduleInfo.codeSize = code.size() * 4;
        moduleInfo.pCode = code.data();
        VkShaderModule module{};
        check(vkCreateShaderModule(device, &moduleInfo, nullptr, &module), "create shader");
        VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        info.layout = layout;
        info.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        info.stage.module = module;
        info.stage.pName = "main";
        info.stage.pSpecializationInfo = constants;
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo reqSubgroup{
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
        if (forceWave32 && constants) {
            reqSubgroup.requiredSubgroupSize = 32;
            if (fullSubgroups) info.stage.flags |= VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
            info.stage.pNext = &reqSubgroup;
        }
        VkPipeline pipeline{};
        const VkResult result = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &info, nullptr, &pipeline);
        vkDestroyShaderModule(device, module, nullptr);
        check(result, "create compute pipeline");
        return pipeline;
    }

    void init(const std::string& shaderDir, const std::string& deviceFilter, bool nativeHalf, bool splitQuery, uint32_t groupSize, bool profileWork, bool specializeHalf) {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName = "FastCollision Vulkan benchmark";
        uint32_t loaderVersion = VK_API_VERSION_1_1;
        if (auto enumVer = reinterpret_cast<PFN_vkEnumerateInstanceVersion>(vkGetInstanceProcAddr(nullptr, "vkEnumerateInstanceVersion")))
            enumVer(&loaderVersion);
        app.apiVersion = loaderVersion >= VK_API_VERSION_1_3 ? VK_API_VERSION_1_3 : VK_API_VERSION_1_1;
        VkInstanceCreateInfo instanceInfo{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        instanceInfo.pApplicationInfo = &app;
        check(vkCreateInstance(&instanceInfo, nullptr, &instance), "create Vulkan instance");
        uint32_t deviceCount{};
        check(vkEnumeratePhysicalDevices(instance, &deviceCount, nullptr), "count devices");
        std::vector<VkPhysicalDevice> devices(deviceCount);
        if (deviceCount) check(vkEnumeratePhysicalDevices(instance, &deviceCount, devices.data()), "list devices");
        uint32_t family{};
        int bestRank = -1;
        for (auto candidate : devices) {
            VkPhysicalDeviceProperties candidateProperties{};
            vkGetPhysicalDeviceProperties(candidate, &candidateProperties);
            if (candidateProperties.apiVersion < VK_API_VERSION_1_1 ||
                std::string(candidateProperties.deviceName).find(deviceFilter) == std::string::npos)
                continue;
            uint32_t count{};
            vkGetPhysicalDeviceQueueFamilyProperties(candidate, &count, nullptr);
            std::vector<VkQueueFamilyProperties> queues(count);
            vkGetPhysicalDeviceQueueFamilyProperties(candidate, &count, queues.data());
            for (uint32_t i = 0; i < count; ++i) {
                if (!(queues[i].queueFlags & VK_QUEUE_COMPUTE_BIT) || !queues[i].timestampValidBits) continue;
                const int rank = candidateProperties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 1 : 0;
                if (rank > bestRank) {
                    bestRank = rank;
                    physical = candidate;
                    properties = candidateProperties;
                    family = i;
                    timestampBits = queues[i].timestampValidBits;
                }
                break;
            }
        }
        if (!physical) throw std::runtime_error("no matching Vulkan 1.1 compute device with timestamps");
        VkPhysicalDeviceSubgroupSizeControlProperties subgroupCtrl{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
        VkPhysicalDeviceSubgroupProperties subgroup{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES};
        VkPhysicalDeviceProperties2 deviceProperties{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
        deviceProperties.pNext = &subgroup;
        const bool hasVulkan13 = app.apiVersion >= VK_API_VERSION_1_3 && properties.apiVersion >= VK_API_VERSION_1_3;
        if (hasVulkan13) subgroup.pNext = &subgroupCtrl;
        vkGetPhysicalDeviceProperties2(physical, &deviceProperties);
        if (hasVulkan13 && subgroup.subgroupSize > 32 &&
            (subgroupCtrl.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
            subgroupCtrl.minSubgroupSize <= 32 && subgroupCtrl.maxSubgroupSize >= 32) {
            VkPhysicalDeviceSubgroupSizeControlFeatures subgroupCtrlFeat{
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES};
            VkPhysicalDeviceFeatures2 checkFeat{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            checkFeat.pNext = &subgroupCtrlFeat;
            vkGetPhysicalDeviceFeatures2(physical, &checkFeat);
            forceWave32 = subgroupCtrlFeat.subgroupSizeControl == VK_TRUE;
            fullSubgroups = forceWave32 && subgroupCtrlFeat.computeFullSubgroups == VK_TRUE;
        }
        const auto required = VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT |
                              VK_SUBGROUP_FEATURE_BALLOT_BIT;
        subgroupEmit = (subgroup.supportedStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
                       (subgroup.supportedOperations & required) == required;
        subgroupVote = subgroupEmit && (subgroup.supportedOperations & VK_SUBGROUP_FEATURE_VOTE_BIT);

        float priority = 1.0f;
        VkDeviceQueueCreateInfo queueInfo{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        queueInfo.queueFamilyIndex = family;
        queueInfo.queueCount = 1;
        queueInfo.pQueuePriorities = &priority;
        VkDeviceCreateInfo deviceInfo{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        deviceInfo.queueCreateInfoCount = 1;
        deviceInfo.pQueueCreateInfos = &queueInfo;
        const char* float16Extension = VK_KHR_SHADER_FLOAT16_INT8_EXTENSION_NAME;
        VkPhysicalDeviceShaderFloat16Int8Features float16Features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES};
        VkPhysicalDeviceSubgroupSizeControlFeatures enableSubgroupCtrl{
            VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES};
        enableSubgroupCtrl.subgroupSizeControl = VK_TRUE;
        enableSubgroupCtrl.computeFullSubgroups = fullSubgroups ? VK_TRUE : VK_FALSE;
        if (forceWave32) deviceInfo.pNext = &enableSubgroupCtrl;
        if (nativeHalf) {
            uint32_t count{};
            check(vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, nullptr), "count extensions");
            std::vector<VkExtensionProperties> extensions(count);
            if (count) check(vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, extensions.data()), "list extensions");
            const bool supported = std::any_of(extensions.begin(), extensions.end(), [float16Extension](const auto& ext) {
                return std::strcmp(ext.extensionName, float16Extension) == 0;
            });
            if (!supported) throw std::runtime_error("native FP16 extension is unavailable on this device");
            VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
            features.pNext = &float16Features;
            vkGetPhysicalDeviceFeatures2(physical, &features);
            if (!float16Features.shaderFloat16) throw std::runtime_error("device does not support shaderFloat16");
            float16Features.shaderInt8 = VK_FALSE;
            float16Features.pNext = forceWave32 ? &enableSubgroupCtrl : nullptr;
            deviceInfo.pNext = &float16Features;
            deviceInfo.enabledExtensionCount = 1;
            deviceInfo.ppEnabledExtensionNames = &float16Extension;
        }
        check(vkCreateDevice(physical, &deviceInfo, nullptr, &device), "create device");
        vkGetDeviceQueue(device, family, 0, &queue);

        VkCommandPoolCreateInfo poolInfo{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        poolInfo.queueFamilyIndex = family;
        poolInfo.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        check(vkCreateCommandPool(device, &poolInfo, nullptr, &pool), "create command pool");
        VkCommandBufferAllocateInfo cmdInfo{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cmdInfo.commandPool = pool;
        cmdInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cmdInfo.commandBufferCount = 1;
        check(vkAllocateCommandBuffers(device, &cmdInfo, &cmd), "allocate command buffer");
        VkFenceCreateInfo fenceInfo{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        check(vkCreateFence(device, &fenceInfo, nullptr, &fence), "create fence");

        const VkDescriptorSetLayoutBinding bindings[]{
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        };
        VkDescriptorSetLayoutCreateInfo descriptorInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        descriptorInfo.bindingCount = static_cast<uint32_t>(std::size(bindings));
        descriptorInfo.pBindings = bindings;
        check(vkCreateDescriptorSetLayout(device, &descriptorInfo, nullptr, &descriptors), "create descriptor layout");
        const VkDescriptorPoolSize poolSizes[]{
            {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2}, {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1},
        };
        VkDescriptorPoolCreateInfo descriptorPoolInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        descriptorPoolInfo.maxSets = 1;
        descriptorPoolInfo.poolSizeCount = static_cast<uint32_t>(std::size(poolSizes));
        descriptorPoolInfo.pPoolSizes = poolSizes;
        check(vkCreateDescriptorPool(device, &descriptorPoolInfo, nullptr, &descriptorPool), "create descriptor pool");
        VkDescriptorSetAllocateInfo setInfo{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
        setInfo.descriptorPool = descriptorPool;
        setInfo.descriptorSetCount = 1;
        setInfo.pSetLayouts = &descriptors;
        check(vkAllocateDescriptorSets(device, &setInfo, &descriptor), "allocate descriptor set");

        VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Step)};
        VkPipelineLayoutCreateInfo layoutInfo{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layoutInfo.setLayoutCount = 1;
        layoutInfo.pSetLayouts = &descriptors;
        layoutInfo.pushConstantRangeCount = 1;
        layoutInfo.pPushConstantRanges = &push;
        check(vkCreatePipelineLayout(device, &layoutInfo, nullptr, &layout), "create pipeline layout");
        refit = makePipeline(shaderDir + "/refit.spv");
        std::string queryName = nativeHalf ? "/query_fp16" : "/query_fp32";
        if (subgroupEmit) queryName += "_subgroup";
        querySize = (forceWave32 && groupSize == 64u) ? 32u : groupSize;
        if (querySize > properties.limits.maxComputeWorkGroupSize[0] ||
            querySize > properties.limits.maxComputeWorkGroupInvocations)
            throw std::runtime_error("query size exceeds device limits");
        std::array<uint32_t, 3> values{splitQuery ? 1u : 0u, querySize, uint32_t(profileWork)};
        const VkSpecializationMapEntry entries[]{{0, 0, sizeof(uint32_t)}, {1, sizeof(uint32_t), sizeof(uint32_t)}, {2, 2 * sizeof(uint32_t), sizeof(uint32_t)}};
        const VkSpecializationInfo specialization{3, entries, sizeof(values), values.data()};
        const std::string queryPath = shaderDir + queryName + ".spv";
        query = makePipeline(queryPath, &specialization);
        const std::string purePath = shaderDir + queryName + "_pure.spv";
        if (specializeHalf) pureQuery = makePipeline(purePath, &specialization);
        if (splitQuery) {
            values[0] = 2u;
            edgeQuery = makePipeline(queryPath, &specialization);
            if (specializeHalf) pureEdgeQuery = makePipeline(purePath, &specialization);
        }
        VkQueryPoolCreateInfo queryInfo{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        queryInfo.queryType = VK_QUERY_TYPE_TIMESTAMP;
        queryInfo.queryCount = 2;
        check(vkCreateQueryPool(device, &queryInfo, nullptr, &timestamps), "create timestamp pool");
    }

    void begin(bool reusable = false) const {
        check(vkResetCommandBuffer(cmd, 0), "reset command buffer");
        VkCommandBufferBeginInfo info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        info.flags = reusable ? 0 : VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        check(vkBeginCommandBuffer(cmd, &info), "begin command buffer");
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, 1, &descriptor, 0, nullptr);
    }

    void finish() const {
        check(vkEndCommandBuffer(cmd), "end command buffer");
        submit();
    }

    void submit() const {
        check(vkResetFences(device, 1, &fence), "reset fence");
        VkSubmitInfo info{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        info.commandBufferCount = 1;
        info.pCommandBuffers = &cmd;
        check(vkQueueSubmit(queue, 1, &info, fence), "submit work");
        check(vkWaitForFences(device, 1, &fence, VK_TRUE, UINT64_MAX), "wait for work");
    }

    void barrier(VkPipelineStageFlags src, VkAccessFlags srcAccess,
                 VkPipelineStageFlags dst, VkAccessFlags dstAccess) const {
        VkMemoryBarrier memory{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
        memory.srcAccessMask = srcAccess;
        memory.dstAccessMask = dstAccess;
        vkCmdPipelineBarrier(cmd, src, dst, 0, 1, &memory, 0, nullptr, 0, nullptr);
    }

    void dispatch(Step step, VkPipeline pipeline, uint32_t groups) const {
        if (groups > properties.limits.maxComputeWorkGroupCount[0])
            throw std::runtime_error("scene exceeds compute dispatch limit");
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        vkCmdPushConstants(cmd, layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(step), &step);
        vkCmdDispatch(cmd, groups, 1, 1);
    }

    uint32_t stageTimestampCount() const { return edgeQuery ? 4 : 3; }

    double elapsed(uint64_t start, uint64_t end) const {
        const uint64_t mask = timestampBits == 64 ? UINT64_MAX : (uint64_t{1} << timestampBits) - 1;
        return double((end - start) & mask) * properties.limits.timestampPeriod / 1e6;
    }

    double milliseconds() const {
        uint64_t ticks[2];
        check(vkGetQueryPoolResults(device, timestamps, 0, 2, sizeof(ticks), ticks, sizeof(uint64_t),
                                    VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "read timestamps");
        return elapsed(ticks[0], ticks[1]);
    }
};

struct Buffer {
    VkDevice device{};
    VkBuffer buffer{};
    VkDeviceMemory memory{};
    void* mapped{};

    ~Buffer() {
        if (mapped) vkUnmapMemory(device, memory);
        if (buffer) vkDestroyBuffer(device, buffer, nullptr);
        if (memory) vkFreeMemory(device, memory, nullptr);
    }

    void init(const Vulkan& vk, VkDeviceSize bytes, VkBufferUsageFlags usage, bool host) {
        device = vk.device;
        VkBufferCreateInfo bufferInfo{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bufferInfo.size = bytes;
        bufferInfo.usage = usage;
        check(vkCreateBuffer(device, &bufferInfo, nullptr, &buffer), "create buffer");
        VkMemoryRequirements requirements{};
        vkGetBufferMemoryRequirements(device, buffer, &requirements);
        VkPhysicalDeviceMemoryProperties properties{};
        vkGetPhysicalDeviceMemoryProperties(vk.physical, &properties);
        const VkMemoryPropertyFlags flags = host
            ? VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            : VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        uint32_t type = 0;
        for (; type < properties.memoryTypeCount; ++type) {
            if ((requirements.memoryTypeBits & (1u << type)) &&
                (properties.memoryTypes[type].propertyFlags & flags) == flags) break;
        }
        if (type == properties.memoryTypeCount) throw std::runtime_error("no compatible buffer memory type");
        VkMemoryAllocateInfo allocation{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        allocation.allocationSize = requirements.size;
        allocation.memoryTypeIndex = type;
        check(vkAllocateMemory(device, &allocation, nullptr, &memory), "allocate buffer memory");
        check(vkBindBufferMemory(device, buffer, memory, 0), "bind buffer memory");
        if (host) check(vkMapMemory(device, memory, 0, bytes, 0, &mapped), "map staging buffer");
    }
};

struct Arena {
    size_t words{};
    uint32_t reserve(size_t count, size_t alignWords = 1) {
        words += (alignWords - words % alignWords) % alignWords;
        if (words > UINT32_MAX || count > UINT32_MAX - words) throw std::runtime_error("buffer exceeds address range");
        uint32_t offset = static_cast<uint32_t>(words);
        words += count;
        return offset;
    }

    Tree tree(uint32_t primitives, uint32_t queries) {
        Tree tree{};
        tree.primitives = reserve(size_t(primitives) * 4, 4);
        tree.primitiveCount = primitives;
        tree.queryCount = primitives ? queries : 0;
        return tree;
    }

    void reserveBounds(Tree& tree) {
        if (!tree.primitiveCount) return;
        FcdBvh8Params layout{};
        uint32_t nodes{};
        fcd_core_build_bvh8_layout(tree.primitiveCount, tree.queryCount, 0, 0.0f, &layout, &nodes);
        tree.root = layout.numLevels - 1;
        if (layout.levelCount[tree.root] != 1) throw std::runtime_error("tree exceeds eight levels");
        std::copy_n(layout.levelOffset, tree.offsets.size(), tree.offsets.begin());
        tree.bounds = reserve(size_t(nodes) * 24, 4);
        if (tree.root >= 3) tree.scratchA = reserve(size_t(fcd_core_ceil_div_u32(tree.primitiveCount, 512)) * 6);
        if (tree.root >= 6) tree.scratchB = reserve(size_t(fcd_core_ceil_div_u32(tree.primitiveCount, 512 * 512)) * 6);
    }
};

uint32_t refitTiles(const Tree& tree, uint32_t level) {
    if (tree.root < level) return 0;
    return fcd_core_ceil_div_u32(fcd_core_ceil_div_u32(tree.primitiveCount, 1u << (3u * level)), 512);
}

void recordDetection(const Vulkan& vk, Step step, const Tree& vt, const Tree& ee, VkQueryPool profile,
                     uint32_t index, bool pureHalf) {
    const VkPipeline query = pureHalf ? vk.pureQuery : vk.query;
    const VkPipeline edgeQuery = pureHalf ? vk.pureEdgeQuery : vk.edgeQuery;
    for (step.level = 0; step.level <= std::max(vt.root, ee.root); step.level += 3) {
        uint32_t groups = refitTiles(vt, step.level) + refitTiles(ee, step.level);
        if (!groups) continue;
        vk.dispatch(step, vk.refit, groups);
        vk.barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    }
    if (profile) vkCmdWriteTimestamp(vk.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, profile, index);
    const uint32_t vertexGroups = fcd_core_ceil_div_u32(vt.queryCount, vk.querySize);
    const uint32_t edgeGroups = fcd_core_ceil_div_u32(ee.queryCount, vk.querySize);
    if (edgeQuery) {
        if (vertexGroups) vk.dispatch(step, query, vertexGroups);
        if (profile) {
            vkCmdWriteTimestamp(vk.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, profile, index + 1);
            vk.barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0);
        }
        if (edgeGroups) vk.dispatch(step, edgeQuery, edgeGroups);
    } else if (vertexGroups + edgeGroups) {
        vk.dispatch(step, query, vertexGroups + edgeGroups);
    }
}

void writePairs(std::ostream& output, const uint32_t* words, uint32_t resultStart, const Tree& tree) {
    const uint32_t count = words[tree.counter - resultStart];
    const uint32_t capacity = tree.queryCount * 4u;
    if (count > capacity) throw std::runtime_error("pair count exceeded buffer capacity");
    write(output, &count, 1);
    const uint32_t* owners = words + tree.results - resultStart;
    write(output, owners, count);
    write(output, owners + capacity, count);
}

using FrameCallback = std::function<void(uint32_t, const uint32_t*, const uint32_t*, uint32_t, const uint32_t*, const uint32_t*, uint32_t)>;

double evaluate(Vulkan& vk, const Scene& scene, std::ostream* output, bool profileStages, bool profileWork,
                bool timingOnly, bool quiet, const FrameCallback& onFrame = {}) {
    std::unique_ptr<FcdCoreMesh, decltype(&fcd_core_mesh_destroy)> mesh(
        fcd_core_mesh_create(scene.rest.data(), scene.vertices, scene.faceIds.data(), scene.faces,
                             scene.edgeIds.data(), scene.edges, 1), fcd_core_mesh_destroy);
    if (!mesh || (!scene.faces && !scene.edges)) throw std::runtime_error("invalid or empty topology");
    const auto view = fcd_core_mesh_view(mesh.get());
    Arena arena;
    const uint32_t positions = arena.reserve(scene.frames.size() / 3 * 4);
    const uint32_t adjacency = arena.reserve(size_t(scene.vertices) * 8);
    const size_t uniformWords = std::max<size_t>(4, vk.properties.limits.minUniformBufferOffsetAlignment / sizeof(uint32_t));
    const uint32_t metadata = arena.reserve(2 * sizeof(Tree) / sizeof(uint32_t), uniformWords);
    Tree vt = arena.tree(scene.faces, scene.vertices);
    Tree ee = arena.tree(scene.edges, scene.edges);
    vt.order = arena.reserve(vt.queryCount);
    const uint32_t warmStart = arena.reserve(0);
    vt.warm = arena.reserve(size_t(vt.queryCount) * 4);
    ee.warm = arena.reserve(size_t(ee.queryCount) * 4);
    const size_t warmWords = arena.words - warmStart;

    FcdBvh8Params edgeLayout{};
    uint32_t edgeNodes{};
    fcd_core_build_bvh8_layout(scene.edges, scene.edges, 0, 0.0f, &edgeLayout, &edgeNodes);
    ee.idMasks = arena.reserve(scene.edges ? size_t(edgeNodes) * 8 : 0, 4);
    const size_t inputWords = arena.words;
    vt.counter = arena.reserve(1);
    ee.counter = arena.reserve(1);
    vt.results = arena.reserve(size_t(vt.queryCount) * 8);
    ee.results = arena.reserve(size_t(ee.queryCount) * 8);
    const uint32_t workOffset = profileWork ? arena.reserve(8) : 0;
    const size_t resultWords = arena.words - inputWords;
    arena.reserveBounds(vt);
    arena.reserveBounds(ee);
    const auto bytes = arena.words * sizeof(uint32_t);
    if (bytes > vk.properties.limits.maxStorageBufferRange)
        throw std::runtime_error("scene exceeds storage buffer range");
    Buffer gpu, staging;
    gpu.init(vk, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                         VK_BUFFER_USAGE_TRANSFER_DST_BIT, false);
    staging.init(vk, std::max(inputWords, resultWords) * sizeof(uint32_t),
                 VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, true);

    auto* words = static_cast<uint32_t*>(staging.mapped);
    std::vector<unsigned char> pureFrame;
    if (vk.pureQuery) pureFrame.assign(scene.steps, 1);
    for (size_t vertex = 0; vertex < scene.frames.size() / 3; ++vertex) {
        const float* xyz = scene.frames.data() + vertex * 3;
        std::memcpy(words + positions + vertex * 4, xyz, 3 * sizeof(float));
        words[positions + vertex * 4 + 3] = 0;
        if (!pureFrame.empty()) {
            auto& eligible = pureFrame[vertex / scene.vertices];
            for (size_t axis = 0; eligible && axis < 3; ++axis) {
                eligible = std::isfinite(xyz[axis]) && std::abs(xyz[axis]) < 65504.0f;
            }
        }
    }
    if (!pureFrame.empty() && !quiet) {
        const auto count = std::count(pureFrame.begin(), pureFrame.end(), 1);
        std::cout << "half routing | " << scene.name << " | " << count << " pure / "
                  << scene.steps - count << " fallback" << std::endl;
    }
    std::memcpy(words + adjacency, view.vert_adj8, size_t(scene.vertices) * 8 * sizeof(uint32_t));
    std::fill_n(words + warmStart, warmWords, invalidId);
    fcd_core_build_bvh8_geometry_raw(scene.rest.data(), scene.vertices, scene.faceIds.data(), scene.faces,
        scene.edgeIds.data(), scene.edges, view.comp_ids, vt.root + 1, ee.root + 1,
        scene.faces ? words + vt.primitives : nullptr, scene.edges ? words + ee.primitives : nullptr,
        scene.faces ? words + vt.order : nullptr, scene.edges ? words + ee.idMasks : nullptr,
        scene.edges ? words + ee.idMasks + 8u * edgeLayout.levelCount[0] : nullptr);
    std::memcpy(words + metadata, &vt, sizeof(vt));
    std::memcpy(words + metadata + sizeof(vt) / sizeof(uint32_t), &ee, sizeof(ee));
    Step step{positions, adjacency, 0, scene.radius * scene.radius, workOffset};

    const VkDescriptorBufferInfo storage{gpu.buffer, 0, bytes};
    const VkDescriptorBufferInfo uniform{gpu.buffer, metadata * sizeof(uint32_t), 2 * sizeof(Tree)};
    VkWriteDescriptorSet descriptorWrites[3]{};
    for (uint32_t i = 0; i < std::size(descriptorWrites); ++i) {
        auto& descriptorWrite = descriptorWrites[i];
        descriptorWrite.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        descriptorWrite.dstSet = vk.descriptor;
        descriptorWrite.dstBinding = i;
        descriptorWrite.descriptorCount = 1;
        descriptorWrite.descriptorType = (i == 2) ? VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        descriptorWrite.pBufferInfo = (i == 2) ? &uniform : &storage;
    }
    vkUpdateDescriptorSets(vk.device, static_cast<uint32_t>(std::size(descriptorWrites)), descriptorWrites, 0, nullptr);

    vk.begin();
    VkBufferCopy upload{0, 0, inputWords * sizeof(uint32_t)};
    vkCmdCopyBuffer(vk.cmd, staging.buffer, gpu.buffer, 1, &upload);
    vk.barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_UNIFORM_READ_BIT);
    vk.finish();

    auto recordFrame = [&](uint32_t frame, VkQueryPool profile = VK_NULL_HANDLE, uint32_t index = 0) {
        step.positions = positions + static_cast<uint32_t>(size_t(frame) * scene.vertices * 4);
        if (profile) vkCmdWriteTimestamp(vk.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, profile, index);
        recordDetection(vk, step, vt, ee, profile, index + 1, !pureFrame.empty() && pureFrame[frame]);
        vk.barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        if (profile) vkCmdWriteTimestamp(vk.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, profile, index + vk.stageTimestampCount() - 1);
    };
    std::array<uint64_t, 8> work{};
    if (!timingOnly) for (uint32_t frame = 0; frame < scene.steps; ++frame) {
        vk.begin();
        recordFrame(frame);
        if (resultWords) {
            vk.barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                       VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            VkBufferCopy download{inputWords * sizeof(uint32_t), 0, resultWords * sizeof(uint32_t)};
            vkCmdCopyBuffer(vk.cmd, gpu.buffer, staging.buffer, 1, &download);
            vk.barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        }
        vk.finish();
        if (output) {
            writePairs(*output, words, static_cast<uint32_t>(inputWords), vt);
            writePairs(*output, words, static_cast<uint32_t>(inputWords), ee);
        }
        if (onFrame) {
            const uint32_t resultStart = static_cast<uint32_t>(inputWords);
            const uint32_t vtCount = words[vt.counter - resultStart];
            const uint32_t vtCap = vt.queryCount * 4u;
            const uint32_t eeCount = words[ee.counter - resultStart];
            const uint32_t eeCap = ee.queryCount * 4u;
            if (vtCount > vtCap || eeCount > eeCap) throw std::runtime_error("pair count exceeded buffer capacity");
            const uint32_t* vtOwners = words + vt.results - resultStart;
            const uint32_t* eeOwners = words + ee.results - resultStart;
            onFrame(frame, vtOwners, vtOwners + vtCap, vtCount, eeOwners, eeOwners + eeCap, eeCount);
        }
        if (profileWork)
            for (size_t i = 0; i < work.size(); ++i) work[i] += words[workOffset - inputWords + i];
    }

    if (profileWork) {
        const double untimed = 0.0;
        if (output) write(*output, &untimed, 1);
        for (uint32_t mode = 0; mode < 2; ++mode) {
            const uint32_t queries = (mode == 0) ? vt.queryCount : ee.queryCount;
            if (!queries) continue;
            const double count = double(queries) * scene.steps;
            const uint64_t* data = work.data() + 4u * mode;
            std::cout << "work | " << scene.name << " | " << (mode == 0 ? "VT" : "EE")
                      << " | " << double(data[0]) / count << " nodes/query"
                      << " | " << double(data[1]) / count << " leaf candidates/query"
                      << " | " << double(data[2]) / count << " distance tests/query"
                      << " | " << double(data[3]) / count << " accepted warm candidates/query" << std::endl;
        }
        return 0.0;
    }

    const uint32_t warmup = std::min(5u, scene.steps - 1);
    constexpr uint32_t repeats = 5;
    auto recordReset = [&] {
        if (warmWords) {
            vkCmdFillBuffer(vk.cmd, gpu.buffer, warmStart * sizeof(uint32_t),
                            warmWords * sizeof(uint32_t), invalidId);
            vk.barrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        }
    };
    vk.begin(true);
    vkCmdResetQueryPool(vk.cmd, vk.timestamps, 0, 2);
    recordReset();
    for (uint32_t frame = 0; frame < warmup; ++frame) recordFrame(frame);
    vkCmdWriteTimestamp(vk.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk.timestamps, 0);
    for (uint32_t frame = warmup; frame < scene.steps; ++frame) recordFrame(frame);
    vkCmdWriteTimestamp(vk.cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, vk.timestamps, 1);
    vk.finish();
    for (uint32_t run = 1; run < 6; ++run) vk.submit();

    std::array<double, 3> times{};
    for (auto& time : times) {
        for (uint32_t repeat = 0; repeat < repeats; ++repeat) {
            vk.submit();
            time += vk.milliseconds();
        }
        time /= (scene.steps - warmup) * repeats;
    }
    std::sort(times.begin(), times.end());
    if (!timingOnly && output) write(*output, &times[1], 1);
    if (!quiet) std::cout << scene.name << " | " << times[1] << " ms/step" << std::endl;
    if (profileStages) {
        const uint32_t sampleCount = scene.steps - warmup;
        const uint32_t stride = vk.stageTimestampCount();
        const uint32_t queryCount = sampleCount * stride;
        struct StagePool {
            VkDevice device;
            VkQueryPool pool{};
            ~StagePool() { vkDestroyQueryPool(device, pool, nullptr); }
        } stage{vk.device};
        VkQueryPoolCreateInfo info{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        info.queryType = VK_QUERY_TYPE_TIMESTAMP;
        info.queryCount = queryCount;
        check(vkCreateQueryPool(vk.device, &info, nullptr, &stage.pool), "create stage timestamp pool");
        vk.begin(true);
        vkCmdResetQueryPool(vk.cmd, stage.pool, 0, queryCount);
        recordReset();
        for (uint32_t frame = 0; frame < warmup; ++frame) recordFrame(frame);
        for (uint32_t sample = 0; sample < sampleCount; ++sample)
            recordFrame(warmup + sample, stage.pool, sample * stride);
        vk.finish();
        std::vector<uint64_t> ticks(queryCount);
        double refitMs = 0.0, firstQueryMs = 0.0, edgeQueryMs = 0.0;
        for (uint32_t repeat = 0; repeat < repeats; ++repeat) {
            vk.submit();
            check(vkGetQueryPoolResults(vk.device, stage.pool, 0, queryCount,
                                        ticks.size() * sizeof(uint64_t), ticks.data(), sizeof(uint64_t),
                                        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT), "read stage timestamps");
            for (uint32_t i = 0; i < queryCount; i += stride) {
                refitMs += vk.elapsed(ticks[i], ticks[i + 1]);
                firstQueryMs += vk.elapsed(ticks[i + 1], ticks[i + 2]);
                if (stride == 4) edgeQueryMs += vk.elapsed(ticks[i + 2], ticks[i + 3]);
            }
        }
        const double samples = double(sampleCount) * repeats;
        std::cout << "stages | " << scene.name << " | " << refitMs / samples << " ms refit";
        if (stride == 4)
            std::cout << " | " << firstQueryMs / samples << " ms VT | " << edgeQueryMs / samples << " ms EE";
        else
            std::cout << " | " << firstQueryMs / samples << " ms query";
        std::cout << std::endl;
    }
    return times[1];
}

struct SuiteSpec {
    std::string label;
    bool nativeHalf;
    bool specializeHalf;
    uint32_t querySize;
};

struct AlgoScore {
    std::string label;
    double totalMs = 0.0;
    double vtCritSum = 0.0;
    double eeCritSum = 0.0;
    double vtRecSum = 0.0;
    double eeRecSum = 0.0;
    double bloatSum = 0.0;
    int invalidCount = 0;
    int sceneCount = 0;
};

double windowRecall(const std::vector<TieGroup>& groups, const std::deque<std::unordered_set<uint64_t>>& window) {
    int slots = 0;
    int hit = 0;
    for (const TieGroup& g : groups) {
        slots += g.slots;
        int found = 0;
        for (uint64_t key : g.members) {
            for (const auto& s : window) {
                if (s.find(key) != s.end()) {
                    ++found;
                    break;
                }
            }
            if (found == g.slots) break;
        }
        hit += found;
    }
    if (slots == 0) return 1.0;
    return static_cast<double>(hit) / static_cast<double>(slots);
}

std::string jsonEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else if (static_cast<unsigned char>(c) < 0x20) {
            char escaped[7];
            std::snprintf(escaped, sizeof(escaped), "\\u%04x", static_cast<unsigned int>(c));
            out += escaped;
        } else out += c;
    }
    return out;
}

std::string defaultShaderDir(const char* argv0) {
    namespace fs = std::filesystem;
    const fs::path exeDir = fs::weakly_canonical(fs::path(argv0)).parent_path();
    for (const fs::path& candidate : {exeDir / "shaders", exeDir.parent_path() / "shaders"}) {
        if (fs::exists(candidate / "refit.spv")) return candidate.string();
    }
    return (exeDir / "shaders").string();
}

int runSuite(const std::string& shaderDir, const std::string& deviceFilter, const std::string& jsonOutPath,
             bool timingOnly, bool fp32Only, bool fp16Only) {
    std::vector<SuiteSpec> candidates;
    if (!fp16Only) candidates.push_back({"bvh8-vulkan (fp32)", false, false, 64u});
    if (!fp32Only) candidates.push_back({"bvh8-vulkan (fp16)", true, true, 64u});

    std::vector<SuiteSpec> specs;
    std::vector<std::unique_ptr<Vulkan>> backends;
    for (const auto& spec : candidates) {
        auto vk = std::make_unique<Vulkan>();
        try {
            vk->init(shaderDir, deviceFilter, spec.nativeHalf, true, spec.querySize, false, spec.specializeHalf);
            specs.push_back(spec);
            backends.push_back(std::move(vk));
        } catch (const std::exception&) {
            if (fp16Only || !spec.nativeHalf) throw;
        }
    }
    if (backends.empty()) throw std::runtime_error("no usable Vulkan backend configuration");

    const std::string devName = backends[0]->properties.deviceName;
    std::printf("# FastCollision Vulkan Benchmark Scoreboard (`%s`)\n", devName.c_str());
    std::printf("Independent frozen CPU spatial-hash oracle | Warmup + Median-of-3 GPU timing | 3-substep temporal recall | VT + EE\n\n");

    const auto scenarios = makeScenarios();
    std::vector<AlgoScore> totals(specs.size());
    for (size_t i = 0; i < specs.size(); ++i) totals[i].label = specs[i].label;

    std::ostringstream jsonScenes;
    jsonScenes << "[\n";

    for (size_t sIdx = 0; sIdx < scenarios.size(); ++sIdx) {
        const auto& sc = scenarios[sIdx];
        const uint32_t vCount = static_cast<uint32_t>(sc.restPos.size() / 3);
        const uint32_t fCount = static_cast<uint32_t>(sc.faces.size() / 3);
        fcd::CollisionMesh mesh(sc.restPos.data(), vCount, sc.faces.data(), fCount);

        std::vector<std::vector<float>> frames(sc.steps);
        for (int s = 0; s < sc.steps; ++s) frames[s] = sc.makeFrame(s);
        Scene scene(sc, mesh, frames);

        std::unordered_map<int, ExactOracleResult> oracles;
        if (!timingOnly) {
            for (int es : sc.evalSteps) {
                oracles.emplace(es, oracle::evaluate(mesh, frames[es], sc.queryRadius, 4));
            }
        }

        std::printf("### %s (`%uV`, `%uF`, `%uE`, `qR=%.4f`)\n",
                    sc.name.c_str(), mesh.vertexCount, mesh.faceCount, mesh.edgeCount, sc.queryRadius);
        std::printf("| Backend | GPU ms/step | VT crit (<0.5r) | EE crit (<0.5r) | VT Top-4 | EE Top-4 | Bloat | Invalid |\n");
        std::printf("|---|---:|---:|---:|---:|---:|---:|---:|\n");

        if (sIdx > 0) jsonScenes << ",\n";
        jsonScenes << "    {\"name\": \"" << jsonEscape(sc.name) << "\", \"results\": [\n";

        for (size_t aIdx = 0; aIdx < specs.size(); ++aIdx) {
            double vtCritSum = 0.0, eeCritSum = 0.0, vtRecSum = 0.0, eeRecSum = 0.0, bloatSum = 0.0;
            int evalN = 0;
            int invalidCnt = 0;
            std::deque<std::unordered_set<uint64_t>> recentVt;
            std::deque<std::unordered_set<uint64_t>> recentEe;

            auto scoreFrame = [&](uint32_t frame, const uint32_t* vtV, const uint32_t* vtF, uint32_t vtCount,
                                  const uint32_t* ee0, const uint32_t* ee1, uint32_t eeCount) {
                std::unordered_set<uint64_t> vtSet;
                vtSet.reserve(vtCount);
                for (uint32_t k = 0; k < vtCount; ++k) {
                    const uint32_t v = vtV[k], f = vtF[k];
                    if (v >= mesh.vertexCount || f >= mesh.faceCount) { ++invalidCnt; continue; }
                    const uint32_t f0 = mesh.faces[f * 3 + 0];
                    const uint32_t f1 = mesh.faces[f * 3 + 1];
                    const uint32_t f2 = mesh.faces[f * 3 + 2];
                    if (v == f0 || v == f1 || v == f2) { ++invalidCnt; continue; }
                    vtSet.insert(oracle::packKey(v, f));
                }

                std::unordered_set<uint64_t> eeSet;
                eeSet.reserve(eeCount);
                for (uint32_t k = 0; k < eeCount; ++k) {
                    const uint32_t a = ee0[k], b = ee1[k];
                    if (a >= mesh.edgeCount || b >= mesh.edgeCount || a == b) { ++invalidCnt; continue; }
                    const uint32_t lo = std::min(a, b), hi = std::max(a, b);
                    const uint32_t u0 = mesh.edges[lo * 2 + 0], u1 = mesh.edges[lo * 2 + 1];
                    const uint32_t v0 = mesh.edges[hi * 2 + 0], v1 = mesh.edges[hi * 2 + 1];
                    if (u0 == v0 || u0 == v1 || u1 == v0 || u1 == v1) { ++invalidCnt; continue; }
                    eeSet.insert(oracle::packKey(lo, hi));
                }

                recentVt.push_back(std::move(vtSet));
                if (recentVt.size() > 3) recentVt.pop_front();
                recentEe.push_back(std::move(eeSet));
                if (recentEe.size() > 3) recentEe.pop_front();

                auto orcIt = oracles.find(static_cast<int>(frame));
                if (orcIt != oracles.end()) {
                    const auto& orc = orcIt->second;
                    vtCritSum += windowRecall(orc.vtCritGroups, recentVt);
                    eeCritSum += windowRecall(orc.eeCritGroups, recentEe);
                    vtRecSum  += windowRecall(orc.vtTopKGroups, recentVt);
                    eeRecSum  += windowRecall(orc.eeTopKGroups, recentEe);
                    const int denom = std::max(1, orc.vtAllCount + orc.eeAllCount);
                    bloatSum += static_cast<double>(vtCount + eeCount) / static_cast<double>(denom);
                    ++evalN;
                }
            };

            const double medianMs = evaluate(*backends[aIdx], scene, nullptr, false, false, timingOnly, true,
                                             timingOnly ? FrameCallback{} : FrameCallback{scoreFrame});
            const double vtCrit = 100.0 * vtCritSum / static_cast<double>(std::max(1, evalN));
            const double eeCrit = 100.0 * eeCritSum / static_cast<double>(std::max(1, evalN));
            const double vtRec  = 100.0 * vtRecSum  / static_cast<double>(std::max(1, evalN));
            const double eeRec  = 100.0 * eeRecSum  / static_cast<double>(std::max(1, evalN));
            const double bloat  = bloatSum / static_cast<double>(std::max(1, evalN));

            std::printf("| %-18s | %6.3f | %5.1f%% | %5.1f%% | %5.1f%% | %5.1f%% | %4.2fx | %d |\n",
                        specs[aIdx].label.c_str(), medianMs, vtCrit, eeCrit, vtRec, eeRec, bloat, invalidCnt);

            if (aIdx > 0) jsonScenes << ",\n";
            jsonScenes << std::fixed << std::setprecision(4)
                       << "      {\"backend\": \"" << jsonEscape(specs[aIdx].label) << "\""
                       << ", \"gpu_ms\": " << medianMs
                       << ", \"vt_crit\": " << vtCrit
                       << ", \"ee_crit\": " << eeCrit
                       << ", \"vt_top4\": " << vtRec
                       << ", \"ee_top4\": " << eeRec
                       << ", \"bloat\": " << bloat
                       << ", \"invalid\": " << invalidCnt << "}";

            totals[aIdx].totalMs += medianMs;
            totals[aIdx].vtCritSum += vtCrit;
            totals[aIdx].eeCritSum += eeCrit;
            totals[aIdx].vtRecSum += vtRec;
            totals[aIdx].eeRecSum += eeRec;
            totals[aIdx].bloatSum += bloat;
            totals[aIdx].invalidCount += invalidCnt;
            totals[aIdx].sceneCount += 1;
        }
        jsonScenes << "\n    ]}";
        std::printf("\n");
    }
    jsonScenes << "\n  ]";

    std::printf("### Overall PR Summary (Vulkan — Suite v3, %zu scenes)\n", scenarios.size());
    std::printf("| Backend | Sum GPU ms (%zu scenes) | Avg VT Crit | Avg EE Crit | Avg VT Top-4 | Avg EE Top-4 | Avg Bloat | Status |\n", scenarios.size());
    std::printf("|---|---:|---:|---:|---:|---:|---:|---|\n");

    bool anyFail = false;
    std::ostringstream jsonSummary;
    jsonSummary << "[\n";
    for (size_t i = 0; i < totals.size(); ++i) {
        const auto& t = totals[i];
        const double n = static_cast<double>(std::max(1, t.sceneCount));
        const double vtC = t.vtCritSum / n, eeC = t.eeCritSum / n;
        const double vtR = t.vtRecSum / n,  eeR = t.eeRecSum / n;
        const double bl  = t.bloatSum / n;
        const bool isFail = !timingOnly && (t.invalidCount > 0 || bl > 2.5 || vtC < 50.0 || eeC < 20.0);
        const bool isPass = !timingOnly && (!isFail && vtC >= 90.0 && eeC >= 80.0);
        if (isFail) anyFail = true;
        const char* statusStr = timingOnly ? "TIMED" : (isFail ? "FAIL" : (isPass ? "PASS" : "WARN"));

        std::printf("| %-18s | **%6.3f ms** | %5.1f%% | %5.1f%% | %5.1f%% | %5.1f%% | %4.2fx | %s |\n",
                    t.label.c_str(), t.totalMs, vtC, eeC, vtR, eeR, bl, statusStr);

        if (i > 0) jsonSummary << ",\n";
        jsonSummary << std::fixed << std::setprecision(4)
                    << "    {\"backend\": \"" << jsonEscape(t.label) << "\""
                    << ", \"sum_gpu_ms\": " << t.totalMs
                    << ", \"avg_vt_crit\": " << vtC
                    << ", \"avg_ee_crit\": " << eeC
                    << ", \"avg_vt_top4\": " << vtR
                    << ", \"avg_ee_top4\": " << eeR
                    << ", \"avg_bloat\": " << bl
                    << ", \"invalid\": " << t.invalidCount
                    << ", \"status\": \"" << statusStr << "\"}";
    }
    jsonSummary << "\n  ]";

    if (!jsonOutPath.empty()) {
        std::ofstream ofs(jsonOutPath);
        if (ofs) {
            ofs << "{\n"
                << "  \"device\": \"" << jsonEscape(devName) << "\",\n"
                << "  \"scenes\": " << jsonScenes.str() << ",\n"
                << "  \"summary\": " << jsonSummary.str() << "\n"
                << "}\n";
        }
    }

    if (anyFail) {
        std::fprintf(stderr, "\nERROR: One or more backends returned FAIL.\n");
        return 1;
    }
    return 0;
}
}

int main(int argc, char** argv) try {
    const bool streamMode = (argc >= 4 && std::strncmp(argv[1], "--", 2) != 0);
    if (!streamMode) {
        std::string shaderDir = defaultShaderDir(argv[0]);
        std::string deviceFilter;
        std::string jsonOutPath;
        bool timingOnly = false, fp32Only = false, fp16Only = false;
        for (int i = 1; i < argc; ++i) {
            if (std::strcmp(argv[i], "--suite") == 0) continue;
            else if (std::strcmp(argv[i], "--shaders") == 0 && i + 1 < argc) shaderDir = argv[++i];
            else if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) deviceFilter = argv[++i];
            else if (std::strcmp(argv[i], "--json") == 0 && i + 1 < argc) jsonOutPath = argv[++i];
            else if (std::strcmp(argv[i], "--timing-only") == 0) timingOnly = true;
            else if (std::strcmp(argv[i], "--fp32-only") == 0) fp32Only = true;
            else if (std::strcmp(argv[i], "--fp16-only") == 0) fp16Only = true;
            else {
                std::cerr << "Usage: fcd-bench-vulkan [--shaders dir] [--device substr] [--json path] [--timing-only] [--fp32-only|--fp16-only]\n"
                          << "       fcd-bench-vulkan frames.bin pairs.bin shader-directory [device substring] [--native-fp16] [--special-fp16] [--profile-stages] [--split-query|--fused-query] [--query-128] [--profile-work] [--timing-only]\n";
                return 2;
            }
        }
        return runSuite(shaderDir, deviceFilter, jsonOutPath, timingOnly, fp32Only, fp16Only);
    }

    std::ifstream input(argv[1], std::ios::binary);
    std::array<char, 8> magic;
    read(input, magic.data(), magic.size());
    if (std::string(magic.data(), magic.size()) != "FCD-FRM1") throw std::runtime_error("invalid frame header");
    uint32_t count;
    read(input, &count, 1);
    Vulkan vk;
    std::string deviceFilter;
    bool nativeHalf = false, profileStages = false, profileWork = false, timingOnly = false;
    bool specializeHalf = false;
    std::optional<bool> splitOverride;
    uint32_t querySize = 64;
    for (int i = 4; i < argc; ++i) {
        if (std::string(argv[i]) == "--native-fp16") nativeHalf = true;
        else if (std::string(argv[i]) == "--profile-stages") profileStages = true;
        else if (std::string(argv[i]) == "--split-query") splitOverride = true;
        else if (std::string(argv[i]) == "--fused-query") splitOverride = false;
        else if (std::string(argv[i]) == "--query-128") querySize = 128;
        else if (std::string(argv[i]) == "--special-fp16") specializeHalf = true;
        else if (std::string(argv[i]) == "--profile-work") profileWork = true;
        else if (std::string(argv[i]) == "--timing-only") timingOnly = true;
        else if (!deviceFilter.empty() || std::strncmp(argv[i], "--", 2) == 0)
            throw std::runtime_error(std::string("invalid option: ") + argv[i]);
        else deviceFilter = argv[i];
    }
    if (profileWork && profileStages) throw std::runtime_error("select one profiling mode per run");
    const bool splitQuery = splitOverride.value_or(true);
    if (specializeHalf && !nativeHalf) throw std::runtime_error("--special-fp16 requires --native-fp16");
    vk.init(argv[3], deviceFilter, nativeHalf, splitQuery, querySize, profileWork, specializeHalf);
    std::cout << vk.properties.deviceName << (nativeHalf ? " | native FP16" : " | packed bounds, FP32 math")
              << (vk.subgroupEmit ? " | subgroup emit" : " | scalar atomic emit")
              << (splitQuery ? " | split " : " | fused ") << querySize << " threads" << std::endl;
    std::ofstream output;
    if (!timingOnly) {
        output.open(argv[2], std::ios::binary);
        write(output, "FCD-PR01", 8);
    }
    for (uint32_t i = 0; i < count; ++i) evaluate(vk, Scene(input), timingOnly ? nullptr : &output, profileStages, profileWork, timingOnly, false);
    if (input.peek() != EOF) throw std::runtime_error("unexpected data after final scene");
    if (!timingOnly) {
        output.close();
        if (!output) throw std::runtime_error("cannot finalize pair stream");
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
