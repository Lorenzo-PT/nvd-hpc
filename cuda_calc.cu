
__global__ void cosine_sim(const float* corpus, const float* queries, float* scores, int N, int Q, int D)
{
    int j= blockIdx.x * blockDim.x + threadIdx.x;  // document i
    int q= blockIdx.y * blockDim.y + threadIdx.y;  // query i

    if (j<N && q<Q) {
        float sum =0.0f;
        for (int d=0;d<D; d++)
            sum+=corpus[(size_t)j*D + d]* queries[q *D+d];
        scores[(size_t)q*N+j]=sum;
    }
}

// Finds the top-K highest similarity matches(hits) for each query q
__global__ void find_topk(const float* scores, const int* self_idx, int* top_idx, float* top_val, int N, int Q, int K)
{
    int q = blockIdx.x * blockDim.x + threadIdx.x;
    if (q>=Q) return;

    for (int k=0;k< K; k++) {
        float best_s=-2.0f;
        int best_j=-1;
        for (int j = 0; j < N; j++) {
            if (j!=self_idx[q]) {
                float s = scores[(size_t)q*N +j];
                // Skip idx
                bool used =false;
                for (int prev= 0; prev<k; prev++)
                    if (top_idx[q* K+prev]==j)used= true;
                if (used==false && s >best_s) {
                    best_s = s;
                    best_j = j;
                }
            }
        }
        top_idx[q * K +k] =best_j;
        top_val[q * K +k] =best_s;
    }
}
