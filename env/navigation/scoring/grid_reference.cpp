// Multi-source shortest paths on an eight-connected, corner-safe walk grid.
#include <cmath>
#include <queue>
#include <vector>
#include <limits>
#include <utility>
extern "C" void goal_field(const unsigned char* walk,int h,int w,double cell,
 const int* seeds,const double* seed_cost,int n,double* dist,int* parent,int* target){
 const int size=h*w;const double inf=std::numeric_limits<double>::infinity();
 for(int i=0;i<size;++i){dist[i]=inf;parent[i]=-1;target[i]=-1;}
 using Item=std::pair<double,int>;std::priority_queue<Item,std::vector<Item>,std::greater<Item>> q;
 for(int k=0;k<n;++k){int p=seeds[k];if(p<0||p>=size||!walk[p])continue;
  if(seed_cost[k]<dist[p]){dist[p]=seed_cost[k];target[p]=k;q.push({dist[p],p});}}
 while(!q.empty()){auto [d,p]=q.top();q.pop();if(d!=dist[p])continue;int x=p%w,y=p/w;
  for(int dy=-1;dy<=1;++dy)for(int dx=-1;dx<=1;++dx){if(!dx&&!dy)continue;
   int xx=x+dx,yy=y+dy;if(xx<0||xx>=w||yy<0||yy>=h)continue;int v=yy*w+xx;
   if(!walk[v]||(dx&&dy&&(!walk[y*w+xx]||!walk[yy*w+x])))continue;
   double nd=d+cell*(dx&&dy?std::sqrt(2.):1.);
   if(nd<dist[v]){dist[v]=nd;parent[v]=p;target[v]=target[p];q.push({nd,v});}
  }
 }
}
