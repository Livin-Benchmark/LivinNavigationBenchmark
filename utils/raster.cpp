// Conservative triangle/grid overlap and height clipping for navigation authoring.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>
struct P {double x,y,z;};
static std::vector<P> clip(const std::vector<P>& in,double z,bool above){
    std::vector<P> out;
    for(size_t i=0;i<in.size();++i){P a=in[i],b=in[(i+1)%in.size()];bool ia=above?a.z>=z:a.z<=z,ib=above?b.z>=z:b.z<=z;
        if(ia)out.push_back(a);
        if(ia!=ib){double t=(z-a.z)/(b.z-a.z);out.push_back({a.x+t*(b.x-a.x),a.y+t*(b.y-a.y),z});}
    }return out;
}
static void fill(unsigned char* mask,int w,int h,const P* t,double ox,double oy,double cell){
    int x0=std::max(0,(int)std::floor((std::min({t[0].x,t[1].x,t[2].x})-ox)/cell));
    int x1=std::min(w-1,(int)std::floor((std::max({t[0].x,t[1].x,t[2].x})-ox)/cell));
    int y0=std::max(0,(int)std::floor((std::min({t[0].y,t[1].y,t[2].y})-oy)/cell));
    int y1=std::min(h-1,(int)std::floor((std::max({t[0].y,t[1].y,t[2].y})-oy)/cell));
    double ax[3],ay[3],lo[3],hi[3],radius[3];
    for(int i=0;i<3;i++){int j=(i+1)%3;ax[i]=t[i].y-t[j].y;ay[i]=t[j].x-t[i].x;
        lo[i]=hi[i]=t[0].x*ax[i]+t[0].y*ay[i];
        for(int k=1;k<3;k++){double p=t[k].x*ax[i]+t[k].y*ay[i];lo[i]=std::min(lo[i],p);hi[i]=std::max(hi[i],p);}
        radius[i]=cell*.5*(std::abs(ax[i])+std::abs(ay[i]));}
    for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
        if(mask[y*w+x])continue;double cx=ox+(x+.5)*cell,cy=oy+(y+.5)*cell;bool hit=true;
        for(int i=0;i<3;i++){double p=cx*ax[i]+cy*ay[i];if(p+radius[i]<lo[i]-1e-9||p-radius[i]>hi[i]+1e-9){hit=false;break;}}
        if(hit)mask[y*w+x]=1;
    }
}
extern "C" void rasterize(const double* data,size_t count,unsigned char* support,unsigned char* blocked,int w,int h,double ox,double oy,double cell,double floor,double height){
    for(size_t i=0;i<count;i++){
        P t[3];for(int j=0;j<3;j++)t[j]={data[i*9+j*3],data[i*9+j*3+1],data[i*9+j*3+2]};
        double low=std::min({t[0].z,t[1].z,t[2].z}),high=std::max({t[0].z,t[1].z,t[2].z});
        if(low>floor+height||high<floor-.06)continue;
        P u={t[1].x-t[0].x,t[1].y-t[0].y,t[1].z-t[0].z},v={t[2].x-t[0].x,t[2].y-t[0].y,t[2].z-t[0].z};
        double nx=u.y*v.z-u.z*v.y,ny=u.z*v.x-u.x*v.z,nz=u.x*v.y-u.y*v.x;
        double norm=std::sqrt(nx*nx+ny*ny+nz*nz);
        if(norm>1e-12&&std::abs(nz)/norm>.98&&low>=floor-.06&&high<=floor+.06)fill(support,w,h,t,ox,oy,cell);
        if(high<floor+.07)continue;
        auto poly=clip({t[0],t[1],t[2]},floor+.07,true);poly=clip(poly,floor+height,false);
        for(size_t j=1;j+1<poly.size();j++){P tri[3]={poly[0],poly[j],poly[j+1]};fill(blocked,w,h,tri,ox,oy,cell);}
    }
}
