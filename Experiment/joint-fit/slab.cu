// Reciprocal normal-view transport. Distance and depth in extinction optical units.
// One path starts along the normal inside the slab. External incidence: unit
// radiance above, no light below, optionally an air-spaced Lambertian plate.
__device__ unsigned pcg(unsigned x) {
    x = x * 747796405u + 2891336453u;
    unsigned word = ((x >> ((x >> 28u) + 4u)) ^ x) * 277803737u;
    return (word >> 22u) ^ word;
}
__device__ float uniform(unsigned key, unsigned event, unsigned dim) {
    // Counter based: an extra random draw in a branch never shifts the other dimensions.
    return ((pcg(key + 0x9e3779b9u * (event * 5u + dim)) >> 9) + 0.5f) * 0x1p-23f;
}
__device__ float fresnel(float u, float eta, float &ut) {
    // eta = incident / transmitted index, u = positive cosine of incidence.
    float k = 1.f - eta*eta*(1.f-u*u);
    ut = sqrtf(fmaxf(0.f,k));
    if (k <= 0.f) return 1.f;
    float a = (eta*u-ut)/(eta*u+ut), b = (u-eta*ut)/(u+eta*ut);
    return .5f*(a*a+b*b);
}
__device__ float scatter(float mu, float g, float u, float phi) {
    // HG inverse CDF in a form that is also stable for g=0.
    float t = 2.f*u - 1.f, h = 1.f + g*t;
    float c = (2.f*t*(1.f+g*g)+g*(3.f-g*g+(1.f+g*g)*t*t))/(2.f*h*h);
    float v = mu*c + sqrtf(fmaxf(0.f,(1-mu*mu)*(1-c*c))) * __cosf(6.283185307f*phi);
    return fminf(1.f,fmaxf(-1.f,v));
}
extern "C" __global__ void paths(const float* configs, const unsigned *streams,
        unsigned seed, int maxdepth, float* totals) {
    const int job=blockIdx.y, lane=threadIdx.x;
    const float *p=configs+job*7;
    const float split=p[0], end=split+p[1], a=p[2], b=p[3], n=p[4], g=p[5], refl=p[6];
    const unsigned path=blockIdx.x*blockDim.x+lane;
    const unsigned key=pcg(pcg(path) ^ pcg(seed + streams[job]*0xd1b54a35u));
    float f0=(n-1.f)/(n+1.f); f0*=f0;
    float result=f0, w=1.f-f0, z=0.f, mu=1.f;
    for(int k=0;k<maxdepth;k++) {
        z -= mu*__logf(uniform(key,k,0));
        if (z>0.f && z<end) {
            w *= (z<split ? a : b);
            mu = scatter(mu,g,uniform(key,k,1),uniform(key,k,2));
        } else {
            float ut;
            float f=fresnel(fabsf(mu),n,ut);
            if (z<=0.f && mu<0.f) {
                z=0.f; result+=w*(1.f-f); w*=f; mu=-mu;
            } else {
                z=end;
                if (refl==0.f) { w*=f; mu=-mu; }
                else if (uniform(key,k,1)<f) { mu=-mu; }
                else {
                    // Reverse path hits the reflector. Draw the cosine-law direction
                    // in air, apply its Fresnel entry and sum repeated gap reflections.
                    float u=sqrtf(uniform(key,k,2));
                    float entry=fresnel(u,1.f/n,ut);
                    mu=-ut; w*=refl*(1.f-entry);
                }
            }
        }
        if (w<.05f) {
            if (uniform(key,k,3)>=w*5.f) { w=0.f; break; }
            w=.2f;
        }
    }
    // Record remaining weight at depth cutoff as well as the signal.
    for(int offset=16;offset;offset/=2){
        result+=__shfl_down_sync(0xffffffffu,result,offset);
        w+=__shfl_down_sync(0xffffffffu,w,offset);
    }
    if ((lane&31)==0){
        int index=((job*gridDim.x+blockIdx.x)*blockDim.x+lane)/32;
        totals[2*index]=result; totals[2*index+1]=w;
    }
}
