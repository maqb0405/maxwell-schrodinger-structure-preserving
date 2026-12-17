"""Finite-element operators for Example 5.1 on the supplied 138-triangle mesh."""
import numpy as np
from scipy import sparse as sp


def weights(nodes,at):
    # Barycentric products on [-1,1] or [0,1]; also exact at a node.
    nodes=np.asarray(nodes)
    q=np.asarray(at).reshape(-1,1)
    return np.column_stack([np.prod((q-np.delete(nodes,j))/(v-np.delete(nodes,j)),axis=1)
                            for j,v in enumerate(nodes)])


class Space:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as archive:
            d = {key: archive[key] for key in archive.files}
        fh,fc=d['fh'],d['fc']
        self.fh,self.fc=fh,fc
        coord=d['xy']
        jac=coord[:,1:]-coord[:,:1]
        area=np.abs(np.linalg.det(jac))/2
        assert abs(sum(area)-4)<1e-12
        b=[];w=[]
        for v,g in ((.445948490915965,.223381589678011),(.091576213509771,.109951743655322)):
            for j in range(3):
                bary=np.full(3,v);bary[j]=1-2*v
                b.append(bary);w.append(g)
        self.w=(area[:,None]*w).ravel()
        def ev(names,free,idx):
            rows=np.broadcast_to(np.arange(len(area)*len(w)).reshape(len(area),len(w),1),
                                 (len(area),len(w),idx.shape[1]))
            cols=np.broadcast_to(idx[:,None,:],rows.shape)
            vals=np.broadcast_to(names,rows.shape)
            out=sp.coo_matrix((vals.ravel(),(rows.ravel(),cols.ravel())),
                              shape=(len(self.w),len(free))).tocsr()[:,free]
            out.eliminate_zeros()
            return out
        one=np.einsum("qv,elv->eql",b,d['scalar'])
        vec=np.einsum("qv,elvc->eqlc",b,d['vector'])
        self.p=ev(one,fh,d['ih'])
        self.gx,self.gy=[ev(d['grad'][:,None,:,j],fh,d['ih']) for j in (0,1)]
        self.ax,self.ay=[ev(vec[:,:,:,j],fc,d['ic']) for j in (0,1)]
        self.curl=ev(d['curl'][:,None,:,0],fc,d['ic'])
        self.pt,self.gxt,self.gyt,self.axt,self.ayt,ct=[
            obj.T.multiply(self.w).tocsr() for obj in (self.p,self.gx,self.gy,self.ax,self.ay,self.curl)]
        def native(name,free,check):
            mat=sp.coo_matrix((d[name+'_v'],(d[name+'_i'],d[name+'_j'])),
                              shape=(len(free),len(free))).tocsr()[free][:,free]
            dif=(mat-check).tocsr()
            assert np.max(np.abs(dif.data),initial=0.)<3e-12
            return mat
        self.m=native('m',fh,self.pt@self.p)
        self.k=native('stiff',fh,self.gxt@self.gx+self.gyt@self.gy)
        self.mc=native('mc',fc,self.axt@self.ax+self.ayt@self.ay)
        self.cc=native('cc',fc,ct@self.curl)
        self.start=(d['start_u'][fh]+1j*d['start_v'][fh],d['start_a'][fc],d['start_e'][fc])

    def nonlinear(self,z,a):
        zq=self.p@z; gx=self.gx@z; gy=self.gy@z
        ax=self.ax@a; ay=self.ay@a
        abs2=zq.real**2+zq.imag**2
        hz=.5*(self.pt@((ax**2+ay**2)*zq-1j*(ax*gx+ay*gy))
               +1j*(self.gxt@(zq*ax)+self.gyt@(zq*ay)))
        minusj=(self.axt@((zq.conj()*gx).imag+abs2*ax)
                +self.ayt@((zq.conj()*gy).imag+abs2*ay))
        return hz.T,minusj.T

    def invariants(self,z,a,e):
        zq=self.p@z
        gx=self.gx@z+1j*(self.ax@a)*zq
        gy=self.gy@z+1j*(self.ay@a)*zq
        return (self.w@(np.abs(zq)**2),
                .5*(self.w@(np.abs(gx)**2+np.abs(gy)**2)+e@(self.mc@e)+a@(self.cc@a)))


def assemble(mesh, directory):
    """Export the basis and mass matrices in the current NGSolve DOF ordering."""
    import ngsolve as ng
    import run_example51 as study
    from field_diagnostics import current_fields

    assert (mesh.ne, mesh.nv) == (138, 86)
    s = study.MSGaussConservative(mesh=mesh, order=1, k=2, dt=0.01, N_T=100,
        enforce_invariants=True, newton_tol=1e-10, newton_maxiter=60, **study.initial_data())
    h,c=s.fes_h1,s.fes_hc
    gh,gc=ng.GridFunction(h),ng.GridFunction(c)
    ghg,gcc=ng.grad(gh),ng.curl(gc)
    scalar=[]; vector=[]; geo=[]; hidx=[]; cidx=[]; curls=[]; grads=[]
    for el in mesh.Elements(ng.VOL):
        trafo=mesh.GetTrafo(el)
        pts=[trafo(x,y) for x,y in ((0,0),(1,0),(0,1),(0.23,0.31))]
        xy=np.array([(ng.x(pt),ng.y(pt)) for pt in pts])
        geo.append(xy[:3])
        ih=list(h.GetDofNrs(el)); ic=list(c.GetDofNrs(el))
        assert len(ih)==3 and len(ic)==6
        hidx.append(ih);cidx.append(ic)
        sv=[];vv=[];gd=[];cu=[]
        for i in ih:
            gh.vec.FV().NumPy()[i]=1
            v=np.array([gh(p) for p in pts])
            assert abs(np.dot([.46,.23,.31],v[:3])-v[3])<1e-12
            sv.append(v[:3]);gd.append(ghg(pts[3]))
            gh.vec.FV().NumPy()[i]=0
        for i in ic:
            gc.vec.FV().NumPy()[i]=1
            v=np.array([gc(p) for p in pts])
            assert np.max(np.abs(np.dot([.46,.23,.31],v[:3])-v[3]))<1e-12
            vv.append(v[:3]);cu.append(gcc(pts[3]))
            gc.vec.FV().NumPy()[i]=0
        scalar.append(sv);vector.append(vv);grads.append(gd);curls.append(cu)
    archive=dict(xy=geo,ih=hidx,ic=cidx,scalar=scalar,vector=vector,grad=grads,curl=curls,
                 fh=list(h.FreeDofs()),fc=list(c.FreeDofs()))
    for name,g in zip(("u","v","a","e"),current_fields(s)):
        archive["start_"+name]=g.vec.FV().NumPy().copy()
    for name,space,op in (("m",h,None),("stiff",h,ng.grad),("mc",c,None),("cc",c,ng.curl)):
        u,v=space.TnT()
        if op: u,v=op(u),op(v)
        form=ng.BilinearForm(space)
        form+=ng.InnerProduct(u,v)*ng.dx
        form.Assemble()
        row,col,val=form.mat.COO()
        for suffix,data in (("i",row),("j",col),("v",val)):
            archive[name+"_"+suffix]=np.array(data)
    np.savez(directory / "spatial.npz", **archive)
