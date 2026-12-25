// The first projection concatenates the 1024 paired shared channels with
// 256 router scores and a scalar gate. In the second launch, the shared
// output and the inputs to the selected NVFP4 experts can run in parallel.
namespace {
template<int NW>
__global__ void joint_up(const unsigned* x,const uint4* packed,bf* mid,
                         bf* logits,bf* gate,int t) {
    project_rows<true,NW,true>(x,packed,mid,t,logits,gate);
}
template<int NW>
__global__ void joint_down(const unsigned* mid,const uint4* packed,bf* out,
                           const bf* logits,int* ids,float* prob,int t,
                           const bf* x,float gs,u32* q,u8* s) {
    if(blockIdx.x<128)project_rows<false,NW>(mid,packed,out,t);
    else select_item(blockIdx.x-128,logits,ids,prob,t,x,gs,q,s);
}
}
extern "C" int joint_route(cudaStream_t stream,int t,int warps,int down,float gs,
          const bf* x,const uint4* w1,const uint4* w2,bf* mid,bf* out,bf* logits,bf* gate,
          int* ids,float* prob,u32* q,u8* s){
    if(t<1||t>8)return -1;
    #define GU(W) joint_up<W><<<81,32*W,0,stream>>>((const unsigned*)x,w1,mid,logits,gate,t)
    switch(warps){case 8:GU(8);break;case 16:GU(16);break;case 32:GU(32);break;default:return -2;}
    #undef GU
    // One extra 256-thread CTA per token can quantize 2048 BF16 inputs.
    #define OUT(W) joint_down<W><<<128+(1+8/W)*t,32*W,0,stream>>>((const unsigned*)mid,w2,out,logits,ids,prob,t,x,gs,q,s)
    switch(down){case 4:OUT(4);break;case 8:OUT(8);break;default:return -3;}
    #undef OUT
    return cudaPeekAtLastError();
}
