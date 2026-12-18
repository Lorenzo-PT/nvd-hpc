#include <omp.h>
#include <math.h>
#include <ctype.h>
#include <stdint.h>
#include <stdlib.h>

double build_tf(const char* buf, const int64_t* off, int n, int dim, float* tf)
{
    int i;
    double t1 = 0;
   // double t2 = 0;
    t1 = omp_get_wtime();
    #pragma omp parallel for
    for (i=0;i< n;i++) {
        int start=off[i];
        int end =off[i+1];
        unsigned int hash= 0;
        int word_len= 0;

        for (int c=start;c<=end; c++) {
            if (c <end && isalnum((unsigned char)buf[c])) {
                hash = hash*31 +(unsigned char)tolower((unsigned char)buf[c]);
                word_len++;
            } else {
                if (word_len>= 3) {
                    int bucket=hash % dim;
                    tf[i*dim+bucket] +=1.0f;
                }
                hash=0;
                word_len= 0;
            }
        }
    }

    return omp_get_wtime()-t1;
}

// weighting
double normalize_tfidf(float* tf, const int* df, int n, int dim, int total_docs)
{
    int i;
    double t1=0;
    double t2=0;
    t1=omp_get_wtime();
    #pragma omp parallel for
    for (i = 0; i < n; i++) {
        float* row= tf+(size_t)i*dim;
        float norm=0.0f;
        //normalize L 1
        for (int b=0; b< dim;b++) {
            if (row[b] >0.0f) {
                float idf = logf((float)total_docs / (1.0f + (float)df[b])) + 1.0f;
                row[b]*=idf;
                norm +=row[b]*row[b];
            }
        }
        norm =sqrtf(norm);
        if (norm > 0.0f)
            for (int b=0; b < dim; b++) {
                row[b]/=norm;
            }
    }

    t2 = omp_get_wtime();
    return t2 - t1;
}