"""Thin Python binding to unmodified cuda/bench/warp_oracle.cpp."""
import ctypes as C
import numpy as np

class Oracle:
    def __init__(self, path, rest, faces, edges):
        lib=self.lib=C.CDLL(str(path))
        p=C.c_void_p
        n=C.c_int
        for fn,args,ret in [
            ('create',[p,n,p,n],p),('destroy',[p],None),('edge_count',[p],n),
            ('topology',[p,p,p],None),('evaluate',[p,p,C.c_float],None),
            ('score',[p,p,n,p,n,p],None)]:
            f=getattr(lib,'fcd_check_'+fn)
            f.argtypes=args
            f.restype=ret
        rest=np.ascontiguousarray(rest,np.float32)
        faces=np.ascontiguousarray(faces,np.uint32)
        self.obj=lib.fcd_check_create(rest.ctypes.data,len(rest),faces.ctypes.data,len(faces))
        assert lib.fcd_check_edge_count(self.obj)==len(edges)
        e=np.empty_like(edges,dtype=np.uint32)
        adj=np.empty((len(rest),8),dtype=np.uint32)
        lib.fcd_check_topology(self.obj,e.ctypes.data,adj.ctypes.data)
        np.testing.assert_array_equal(e,edges)

    def evaluate(self,x,r):
        a=np.ascontiguousarray(x,np.float32)
        self.lib.fcd_check_evaluate(self.obj,a.ctypes.data,float(r))

    def score(self,window):
        def keys(i):
            pairs=set.union(*(s[i] for s in window))
            return np.array([(int(a)<<32)|int(b) for a,b in pairs],np.uint64)
        v,e=keys(0),keys(1)
        result=np.zeros(5,np.float64)
        self.lib.fcd_check_score(self.obj,v.ctypes.data,len(v),e.ctypes.data,len(e),result.ctypes.data)
        return result[:4]

    def close(self):
        if self.obj:
            self.lib.fcd_check_destroy(self.obj)
            self.obj=None
