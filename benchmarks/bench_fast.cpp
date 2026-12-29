// Fused Yee bulk update and sparse CPML corrections for distant reference grids.
// Default CPML profile and outer PEC are identical to the Python comparator.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

struct RefGrid {
    int n[3], cells, stride[3], halo_volume;
    double dt;
    std::vector<double> memory[2][3][2][2], a[2][2], b[2][2];

    RefGrid(int x, int y, int z, int width, double step) : n{x,y,z}, cells(width), dt(step) {
        stride[2]=1; stride[1]=z+2; stride[0]=(y+2)*(z+2);
        halo_volume=(x+2)*stride[0];
        const double sigma_max=-4.*std::log(1.e-6)/(2*cells);
        for (int p=0;p<2;++p) for (int side=0;side<2;++side) {
            a[p][side].resize(cells); b[p][side].resize(cells);
            for (int k=0;k<cells;++k) {
                const double shift=p==0 ? .5 : 0.;
                const double depth=(side==0 ? cells-k-shift : k+shift)/cells;
                const double sigma=sigma_max*depth*depth*depth;
                const double alpha=.05*(1-depth);
                b[p][side][k]=std::exp(-(sigma+alpha)*dt);
                a[p][side][k]=sigma*std::expm1(-(sigma+alpha)*dt)/(sigma+alpha);
            }
            for (int d=0;d<3;++d) for (int t=0;t<2;++t)
                memory[p][d][side][t].resize(std::size_t(cells)*n[(d+1)%3]*n[(d+2)%3]);
        }
    }

    void advance(int p, double *dest, const double *src) {
        const int dir=p==0 ? 1 : -1;
        const double scale=p==0 ? -dt : dt;
        const double fac=scale*dir;
        const std::size_t v=halo_volume;
        const auto s0=src,s1=src+v,s2=src+2*v;
        auto d0=dest,d1=dest+v,d2=dest+2*v;
        const int dx=dir*stride[0],dy=dir*stride[1],dz=dir;
        #pragma omp parallel for schedule(static)
        for (int i=1;i<=n[0];++i) for (int j=1;j<=n[1];++j) {
            const int first=i*stride[0]+j*stride[1]+1;
            #pragma omp simd
            for (int l=first;l<first+n[2];++l) {
                d0[l]+=fac*((s2[l+dy]-s2[l])-(s1[l+dz]-s1[l]));
                d1[l]+=fac*((s0[l+dz]-s0[l])-(s2[l+dx]-s2[l]));
                d2[l]+=fac*((s1[l+dx]-s1[l])-(s0[l+dy]-s0[l]));
            }
        }
        for (int d=0;d<3;++d) for (int side=0;side<2;++side) {
            const int first=side==0 ? 0:n[d]-cells;
            const int c1=(d+1)%3, c2=(d+2)%3;
            const double *u1=src+c1*v, *u2=src+c2*v;
            double *o1=dest+c1*v, *o2=dest+c2*v;
            double *m1=memory[p][d][side][0].data(),*m2=memory[p][d][side][1].data();
            const int count[3]={d==0?cells:n[0],d==1?cells:n[1],d==2?cells:n[2]};
            const auto ac=a[p][side].data(),bc=b[p][side].data();
            const int step=dir*stride[d];
            #pragma omp parallel for schedule(static)
            for (int i=0;i<count[0];++i) for(int j=0;j<count[1];++j) {
                const int base=(i+1)*stride[0]+(j+1)*stride[1]+1+first*stride[d];
                const int mb=(i*count[1]+j)*count[2];
                #pragma omp simd
                for(int k=0;k<count[2];++k) {
                    const int l=base+k,m=mb+k,grade=(d==0?i:d==1?j:k);
                    m1[m]=bc[grade]*m1[m]+ac[grade]*dir*(u1[l+step]-u1[l]);
                    m2[m]=bc[grade]*m2[m]+ac[grade]*dir*(u2[l+step]-u2[l]);
                    o2[l]+=scale*m1[m];
                    o1[l]-=scale*m2[m];
                }
            }
        }
    }
    void step(double *e, double *bfield) {
        advance(0,bfield,e);
        advance(1,e,bfield);
        for(int d=0;d<3;++d) {
            const int c1=(d+1)%3,c2=(d+2)%3;
            for(int i=0;i<n[c1];++i) for(int j=0;j<n[c2];++j) {
                const int l=stride[0]+stride[1]+1+i*stride[c1]+j*stride[c2];
                e[c1*halo_volume+l]=0.; e[c2*halo_volume+l]=0.;
            }
        }
    }
};

extern "C" {
void *ref_create(int x,int y,int z,int cells,double dt){return new RefGrid(x,y,z,cells,dt);}
void ref_advance(void *h,double *e,double *b){static_cast<RefGrid*>(h)->step(e,b);}
void ref_free(void *h){delete static_cast<RefGrid*>(h);}
}
