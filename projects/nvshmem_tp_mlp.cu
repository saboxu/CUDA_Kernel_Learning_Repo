/**
 * TP MLP v5: Multi-GPU (2-8 GPUs) WarpGEMV + Pipeline Overlap
 * ==============================================================
 * Columns: NCCL | WarpGEMV(put+barrier+sum) | Pipe(pipelined)
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <nvshmem.h>
#include <nvshmemx.h>
#include <nccl.h>

#define UID_FILE      "/tmp/nvshmem_tp_mlp_uid.bin"
#define NCCL_UID_FILE "/tmp/nvshmem_tp_mlp_nccl_uid.bin"

#define CUDA_CHECK(c) do { cudaError_t _e=c; if(_e!=cudaSuccess){fprintf(stderr,"CUDA %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(_e));exit(1);}}while(0)
#define CUBLAS_CHECK(c) do { cublasStatus_t _s=c; if(_s!=CUBLAS_STATUS_SUCCESS){fprintf(stderr,"cuBLAS %s:%d %d\n",__FILE__,__LINE__,_s);exit(1);}}while(0)
#define NCCL_CHECK(c) do { ncclResult_t _r=c; if(_r!=ncclSuccess){fprintf(stderr,"NCCL %s:%d %s\n",__FILE__,__LINE__,ncclGetErrorString(_r));exit(1);}}while(0)

static inline double now_us() {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec*1e6 + ts.tv_nsec/1e3;
}

#define WARP_SIZE 32
#define WARPS_PER_BLOCK 8
#define THREADS_PER_BLOCK (WARP_SIZE * WARPS_PER_BLOCK)

__global__ void ew_mul_gelu_kernel(float *gate, const float *up, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float g = gate[i]; gate[i] = g * 0.5f * (1.0f + erff(g * 0.707106781f)) * up[i]; }
}

// Warp GEMV + put to ALL peers
__global__ void warp_gemv_gelu_put_all_kernel(
    const float *x, const float *W_gate, const float *W_up,
    float *hidden_out, float *sym_buf, int ffn_h, int h, int n_ranks, int my_pe)
{
    int warp_id = threadIdx.x / WARP_SIZE;
    int lane_id = threadIdx.x % WARP_SIZE;
    int out_idx = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (out_idx >= ffn_h) return;
    float gate_acc = 0.0f, up_acc = 0.0f;
    int base = out_idx * h;
    for (int j = lane_id; j < h; j += WARP_SIZE) {
        float xj = x[j];
        gate_acc += W_gate[base + j] * xj;
        up_acc   += W_up  [base + j] * xj;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        gate_acc += __shfl_xor_sync(0xffffffff, gate_acc, off);
        up_acc   += __shfl_xor_sync(0xffffffff, up_acc, off);
    }
    if (lane_id == 0) {
        float gelu = gate_acc * 0.5f * (1.0f + erff(gate_acc * 0.707106781f));
        float hidden = gelu * up_acc;
        hidden_out[out_idx] = hidden;
        // Put to ALL other PEs: each PE's data goes to sym_buf[my_pe * ffn_h + out_idx]
        // on every remote PE's symmetric memory
        for (int p = 0; p < n_ranks; p++) {
            if (p != my_pe) {
                nvshmem_float_p(&sym_buf[my_pe * ffn_h + out_idx], hidden, p);
            }
        }
    }
}

// Sum all ranks' contributions: sym_buf[rank*ffn_h : (rank+1)*ffn_h]
__global__ void allreduce_sum_kernel(const float *local, const float *sym_buf,
                                      float *output, int ffn_h, int n_ranks) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ffn_h) return;
    float sum = local[i];
    for (int p = 0; p < n_ranks; p++) {
        sum += sym_buf[p * ffn_h + i];
    }
    output[i] = sum;
}

__global__ void fill_kernel(float *buf, float val, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) buf[i] = val;
}

static const int bench_hidden[] = {64,128,256,512,1024,2048,4096,8192,16384,32768};
static const int num_hidden = sizeof(bench_hidden)/sizeof(bench_hidden[0]);

int main(int argc, char *argv[]) {
    int my_rank=0, n_ranks=2;
    for(int i=1;i<argc;i++){
        if(!strcmp(argv[i],"--rank")&&i+1<argc) my_rank=atoi(argv[++i]);
        if(!strcmp(argv[i],"--nranks")&&i+1<argc) n_ranks=atoi(argv[++i]);
    }
    nvshmemx_uniqueid_t uid; memset(&uid,0,sizeof(uid));
    if(my_rank==0){nvshmemx_get_uniqueid(&uid);FILE*f=fopen(UID_FILE,"wb");fwrite(&uid,sizeof(uid),1,f);fclose(f);}
    else{for(int t=0;t<200;t++){FILE*f=fopen(UID_FILE,"rb");if(f){fread(&uid,sizeof(uid),1,f);fclose(f);goto uid_ok;}usleep(50000);}fprintf(stderr,"Timeout\n");return 1;}
uid_ok:
    {int nd;CUDA_CHECK(cudaGetDeviceCount(&nd));CUDA_CHECK(cudaSetDevice(my_rank%nd));}
    nvshmemx_init_attr_t attr; memset(&attr,0,sizeof(attr));
    nvshmemx_set_attr_uniqueid_args(my_rank,n_ranks,&uid,&attr);
    nvshmemx_init_attr(NVSHMEMX_INIT_WITH_UNIQUEID,&attr);
    int my_pe=nvshmem_my_pe();
    printf("[PE %d/%d] NVSHMEM ready\n",my_pe,n_ranks);

    ncclUniqueId nccl_uid; ncclComm_t nccl_comm;
    if(my_rank==0){ncclGetUniqueId(&nccl_uid);FILE*f=fopen(NCCL_UID_FILE,"wb");fwrite(&nccl_uid,sizeof(nccl_uid),1,f);fclose(f);}
    else{for(int t=0;t<200;t++){FILE*f=fopen(NCCL_UID_FILE,"rb");if(f){fread(&nccl_uid,sizeof(nccl_uid),1,f);fclose(f);goto nccl_ok;}usleep(50000);}fprintf(stderr,"Timeout NCCL\n");return 1;}
nccl_ok:
    NCCL_CHECK(ncclCommInitRank(&nccl_comm,n_ranks,nccl_uid,my_rank));
    printf("[PE %d] NCCL ready\n",my_pe);

    cublasHandle_t cb; CUBLAS_CHECK(cublasCreate(&cb));
    cudaStream_t strm,strm_d; CUDA_CHECK(cudaStreamCreate(&strm)); CUDA_CHECK(cudaStreamCreate(&strm_d));

    const int warmup=100,iters=1000,pipe_d=64;
    printf("\n TP MLP v5: %d-GPU WarpGEMV + Pipeline Overlap\n",n_ranks);
    printf("==============================================================================\n");
    printf("%-6s %-8s %-8s %12s %12s %12s %8s\n","Model","H","FFN_h","NCCL(us)","Warp(us)","Pipe(us)","Speedup");
    printf("------------------------------------------------------------------------------\n");

    for(int s=0;s<num_hidden;s++){
        int H=bench_hidden[s], h=H/n_ranks, ffn_h=4*h;
        int blk=(ffn_h+WARPS_PER_BLOCK-1)/WARPS_PER_BLOCK, sblk=(ffn_h+255)/256;
        int sym_total = n_ranks * ffn_h;  // total sym buf: all ranks' contributions
        float alpha=1,beta=0;

        float *x,*Wg,*Wu,*Wd,*go,*uo,*mo,*nt;
        CUDA_CHECK(cudaMalloc(&x,h*4));CUDA_CHECK(cudaMalloc(&Wg,(size_t)h*ffn_h*4));CUDA_CHECK(cudaMalloc(&Wu,(size_t)h*ffn_h*4));
        CUDA_CHECK(cudaMalloc(&Wd,(size_t)ffn_h*H*4));CUDA_CHECK(cudaMalloc(&go,ffn_h*4));CUDA_CHECK(cudaMalloc(&uo,ffn_h*4));
        CUDA_CHECK(cudaMalloc(&mo,H*4));CUDA_CHECK(cudaMalloc(&nt,ffn_h*4));
        float *sb=(float*)nvshmem_malloc(sym_total*4);CUDA_CHECK(cudaMemset(sb,0,sym_total*4));

        {int x_blk=(h+255)/256;fill_kernel<<<x_blk,256,0,strm>>>(x,1.0f,h);
        int W_blk=(h*ffn_h+255)/256;fill_kernel<<<W_blk,256,0,strm>>>(Wg,1.0f,h*ffn_h);
        fill_kernel<<<W_blk,256,0,strm>>>(Wu,2.0f,h*ffn_h);
        int Wd_blk=(ffn_h*H+255)/256;fill_kernel<<<Wd_blk,256,0,strm>>>(Wd,3.0f,ffn_h*H);
        CUDA_CHECK(cudaStreamSynchronize(strm));}

        // ============================================================
        // 1. NCCL baseline
        // ============================================================
        CUBLAS_CHECK(cublasSetStream(cb,strm));
        CUDA_CHECK(cudaDeviceSynchronize());
        for(int w=0;w<warmup;w++){
            CUBLAS_CHECK(cublasSgemm(cb,CUBLAS_OP_N,CUBLAS_OP_N,ffn_h,1,h,&alpha,Wg,ffn_h,x,h,&beta,go,ffn_h));
            CUBLAS_CHECK(cublasSgemm(cb,CUBLAS_OP_N,CUBLAS_OP_N,ffn_h,1,h,&alpha,Wu,ffn_h,x,h,&beta,uo,ffn_h));
            ew_mul_gelu_kernel<<<sblk,256,0,strm>>>(go,uo,ffn_h);CUDA_CHECK(cudaGetLastError());
            NCCL_CHECK(ncclAllReduce(go,nt,ffn_h,ncclFloat,ncclSum,nccl_comm,strm));
            CUBLAS_CHECK(cublasSgemm(cb,CUBLAS_OP_N,CUBLAS_OP_N,H,1,ffn_h,&alpha,Wd,H,nt,ffn_h,&beta,mo,H));
        }
        CUDA_CHECK(cudaStreamSynchronize(strm));
        double t0=now_us();
        for(int i=0;i<iters;i++){
            CUBLAS_CHECK(cublasSgemm(cb,CUBLAS_OP_N,CUBLAS_OP_N,ffn_h,1,h,&alpha,Wg,ffn_h,x,h,&beta,go,ffn_h));
            CUBLAS_CHECK(cublasSgemm(cb,CUBLAS_OP_N,CUBLAS_OP_N,ffn_h,1,h,&alpha,Wu,ffn_h,x,h,&beta,uo,ffn_h));
            ew_mul_gelu_kernel<<<sblk,256,0,strm>>>(go,uo,ffn_h);CUDA_CHECK(cudaGetLastError());
            NCCL_CHECK(ncclAllReduce(go,nt,ffn_h,ncclFloat,ncclSum,nccl_comm,strm));
            CUBLAS_CHECK(cublasSgemm(cb,CUBLAS_OP_N,CUBLAS_OP_N,H,1,ffn_h,&alpha,Wd,H,nt,ffn_h,&beta,mo,H));
        }
        CUDA_CHECK(cudaStreamSynchronize(strm));
        double nccl_avg=(now_us()-t0)/iters;

        // ============================================================
        // 2. WarpGEMV: gemv+put_to_all -> barrier -> sum_all -> gemm_down
        // ============================================================
        CUBLAS_CHECK(cublasSetStream(cb,strm));CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemset(sb,0,sym_total*4));CUDA_CHECK(cudaStreamSynchronize(strm));
        for(int w=0;w<warmup;w++){
            warp_gemv_gelu_put_all_kernel<<<blk,THREADS_PER_BLOCK,0,strm>>>(
                x,Wg,Wu,nt,sb,ffn_h,h,n_ranks,my_pe);
            CUDA_CHECK(cudaGetLastError());
            nvshmemx_barrier_all_on_stream(strm);
            allreduce_sum_kernel<<<sblk,256,0,strm>>>(nt,sb,nt,ffn_h,n_ranks);
            CUDA_CHECK(cudaGetLastError());
            CUBLAS_CHECK(cublasSgemm(cb,CUBLAS_OP_N,CUBLAS_OP_N,H,1,ffn_h,&alpha,Wd,H,nt,ffn_h,&beta,mo,H));
        }
        CUDA_CHECK(cudaStreamSynchronize(strm));
        t0=now_us();
        for(int i=0;i<iters;i++){
            warp_gemv_gelu_put_all_kernel<<<blk,THREADS_PER_BLOCK,0,strm>>>(
                x,Wg,Wu,nt,sb,ffn_h,h,n_ranks,my_pe);
            CUDA_CHECK(cudaGetLastError());
            nvshmemx_barrier_all_on_stream(strm);
            allreduce_sum_kernel<<<sblk,256,0,strm>>>(nt,sb,nt,ffn_h,n_ranks);
            CUDA_CHECK(cudaGetLastError());
            CUBLAS_CHECK(cublasSgemm(cb,CUBLAS_OP_N,CUBLAS_OP_N,H,1,ffn_h,&alpha,Wd,H,nt,ffn_h,&beta,mo,H));
        }
        CUDA_CHECK(cudaStreamSynchronize(strm));
        double warp_avg=(now_us()-t0)/iters;

        // ============================================================
        // 3. Pipeline: dual-stream overlap
        // ============================================================
        cudaStream_t sg,sd; CUDA_CHECK(cudaStreamCreate(&sg)); CUDA_CHECK(cudaStreamCreate(&sd));
        CUBLAS_CHECK(cublasSetStream(cb,sd));
        float *x2[2],*h2[2],*d2[2],*o2[2];
        float *s2[2];
        for(int b=0;b<2;b++){
            CUDA_CHECK(cudaMalloc(&x2[b],h*4));CUDA_CHECK(cudaMalloc(&h2[b],ffn_h*4));
            CUDA_CHECK(cudaMalloc(&d2[b],ffn_h*4));CUDA_CHECK(cudaMalloc(&o2[b],H*4));
            s2[b]=(float*)nvshmem_malloc(sym_total*4);CUDA_CHECK(cudaMemset(s2[b],0,sym_total*4));
            {int xblk=(h+255)/256;fill_kernel<<<xblk,256,0,sg>>>(x2[b],1.0f,h);
             fill_kernel<<<sblk,256,0,sg>>>(h2[b],0.0f,ffn_h);}
            fill_kernel<<<sblk,256,0,sg>>>(d2[b],0.0f,ffn_h);
            {int o_blk=(H+255)/256;fill_kernel<<<o_blk,256,0,sg>>>(o2[b],0.0f,H);}
        }
        CUDA_CHECK(cudaDeviceSynchronize());nvshmem_barrier_all();

        for(int w=0;w<warmup/pipe_d;w++){
            for(int t=0;t<pipe_d;t++){
                int b=t&1;
                warp_gemv_gelu_put_all_kernel<<<blk,THREADS_PER_BLOCK,0,sg>>>(
                    x2[b],Wg,Wu,h2[b],s2[b],ffn_h,h,n_ranks,my_pe);
                CUDA_CHECK(cudaGetLastError());
                if(t>0){int p=(t-1)&1;CUBLAS_CHECK(cublasSgemm(cb,CUBLAS_OP_N,CUBLAS_OP_N,H,1,ffn_h,&alpha,Wd,H,d2[p],ffn_h,&beta,o2[p],H));}
            }
            CUDA_CHECK(cudaStreamSynchronize(sg));nvshmemx_barrier_all_on_stream(sg);
            for(int t=0;t<pipe_d;t++){int b=t&1;allreduce_sum_kernel<<<sblk,256,0,sg>>>(h2[b],s2[b],d2[b],ffn_h,n_ranks);CUDA_CHECK(cudaGetLastError());}
            CUDA_CHECK(cudaStreamSynchronize(sg));CUDA_CHECK(cudaStreamSynchronize(sd));
        }

        CUDA_CHECK(cudaDeviceSynchronize());nvshmem_barrier_all();
        t0=now_us();int total=0;
        for(int i=0;i<iters/pipe_d;i++){
            for(int t=0;t<pipe_d;t++){
                int b=t&1;
                warp_gemv_gelu_put_all_kernel<<<blk,THREADS_PER_BLOCK,0,sg>>>(
                    x2[b],Wg,Wu,h2[b],s2[b],ffn_h,h,n_ranks,my_pe);
                CUDA_CHECK(cudaGetLastError());
                if(t>0){int p=(t-1)&1;CUBLAS_CHECK(cublasSgemm(cb,CUBLAS_OP_N,CUBLAS_OP_N,H,1,ffn_h,&alpha,Wd,H,d2[p],ffn_h,&beta,o2[p],H));}
            }
            CUDA_CHECK(cudaStreamSynchronize(sg));nvshmemx_barrier_all_on_stream(sg);
            for(int t=0;t<pipe_d;t++){int b=t&1;allreduce_sum_kernel<<<sblk,256,0,sg>>>(h2[b],s2[b],d2[b],ffn_h,n_ranks);CUDA_CHECK(cudaGetLastError());}
            CUDA_CHECK(cudaStreamSynchronize(sg));
            int last=(pipe_d-1)&1;
            CUBLAS_CHECK(cublasSgemm(cb,CUBLAS_OP_N,CUBLAS_OP_N,H,1,ffn_h,&alpha,Wd,H,d2[last],ffn_h,&beta,o2[last],H));
            CUDA_CHECK(cudaStreamSynchronize(sd));total+=pipe_d;
        }
        double pipe_avg=(now_us()-t0)/total;

        double best=nccl_avg;
        if(warp_avg<best)best=warp_avg;
        if(pipe_avg<best)best=pipe_avg;
        double sp=nccl_avg/best;

        const char *mod="?";
        if(H<=64)mod="tiny";else if(H<=256)mod="nano";else if(H<=1024)mod="~0.5B";
        else if(H<=4096)mod="~7B";else if(H<=16384)mod="~70B";else mod=">100B";

        printf("%-6s %-8d %-8d %10.2fus %10.2fus %10.2fus %7.2fx\n",
               mod,H,ffn_h,nccl_avg,warp_avg,pipe_avg,sp);

        CUDA_CHECK(cudaFree(x));CUDA_CHECK(cudaFree(Wg));CUDA_CHECK(cudaFree(Wu));CUDA_CHECK(cudaFree(Wd));
        CUDA_CHECK(cudaFree(go));CUDA_CHECK(cudaFree(uo));CUDA_CHECK(cudaFree(mo));CUDA_CHECK(cudaFree(nt));
        nvshmem_free(sb);
        for(int b=0;b<2;b++){CUDA_CHECK(cudaFree(x2[b]));CUDA_CHECK(cudaFree(h2[b]));CUDA_CHECK(cudaFree(d2[b]));CUDA_CHECK(cudaFree(o2[b]));nvshmem_free(s2[b]);}
        CUDA_CHECK(cudaStreamDestroy(sg));CUDA_CHECK(cudaStreamDestroy(sd));
    }

    CUBLAS_CHECK(cublasSetStream(cb,strm_d));
    cublasDestroy(cb);CUDA_CHECK(cudaStreamDestroy(strm));CUDA_CHECK(cudaStreamDestroy(strm_d));
    ncclCommDestroy(nccl_comm);nvshmem_finalize();
    if(my_pe==0){remove(UID_FILE);remove(NCCL_UID_FILE);}
    printf("[PE %d] Done.\n",my_pe);
    return 0;
}
