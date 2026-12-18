import os, glob, json, zipfile, ctypes, subprocess
from collections import Counter
import numpy as np
from mpi4py import MPI  # [REF: Lecture 7 - MPI Scatter, Gather, Allreduce]

DIM = 512       # vector 
QUERIES = 256   # number of cve's to match 
K = 5           # top-K neighbors
BLOCK = 16     # threads/block

        
def load_cves(folder):
    records = []
    for path in sorted(glob.glob(os.path.join(folder, "nvdcve-2.0-*.json.zip"))):
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                if not name.endswith(".json"): 
                    continue
                    #item in data search
                for item in json.loads(z.read(name)).get("vulnerabilities", []):
                    cve = item.get("cve", {})

                    if cve.get("vulnStatus") == "Rejected": 
                        continue
                    desc=""
                    for d in cve.get("descriptions", []):
                        if d.get("lang")=="en":
                            desc = d.get("value","")
                            break
                    score =-1.0
                    metrics =cve.get("metrics") or{}
                    for key in ("cvssMetricV31","cvssMetricV40","cvssMetricV30", "cvssMetricV2"):
                        if metrics.get(key):
                            score=float(metrics[key][0]["cvssData"].get("baseScore",-1.0))
                            break
                    vendors=set()
                    for cfg in cve.get("configurations")or []:
                        for node in cfg.get("nodes") or[]:
                            for c in node.get("cpeMatch")or []:
                                parts =c.get("criteria","").split(":")
                                if len(parts)>4:
                                    vendors.add(parts[3] +":"+parts[4])

                    records.append((cve["id"],cve.get("published", "")[:10],
                                    desc,score,";".join(sorted(vendors))))
    return records

os.environ.setdefault("OMP_NUM_THREADS", "4")   # [REF: openmp_example2.py - %env OMP_NUM_THREADS=8]

def setup_omp():
    lib= ctypes.CDLL("./libnvd.so")
    f32= np.ctypeslib.ndpointer(np.float32,flags="C")
    i32=np.ctypeslib.ndpointer(np.int32,flags="C")
    i64=np.ctypeslib.ndpointer(np.int64,flags="C")

    lib.build_tf.argtypes=[ctypes.c_char_p,i64,ctypes.c_int, ctypes.c_int,f32]
    lib.build_tf.restype= ctypes.c_double

    lib.normalize_tfidf.argtypes=[f32, i32,ctypes.c_int,ctypes.c_int, ctypes.c_int]
    lib.normalize_tfidf.restype=ctypes.c_double
    return lib


def run_gpu(corpus, qidx):
    #cudaMalloc H2D- kernel -D2H - cudaFree]
    import pycuda.autoinit
    import pycuda.driver as drv
    from pycuda.compiler import SourceModule

    with open("cuda_calc.cu") as f:
        mod = SourceModule(f.read())
    cosine_sim = mod.get_function("cosine_sim")
    find_topk = mod.get_function("find_topk")

    N,D = corpus.shape
    Q =len(qidx)
    queries= np.ascontiguousarray(corpus[qidx])
    self_idx=qidx.astype(np.int32)
    out_idx=np.empty((Q,K),np.int32)
    out_val= np.empty((Q,K), np.float32)

    size_corpus = corpus.nbytes
    size_scores = Q* N*4
    d_corp = drv.mem_alloc(size_corpus)
    d_q= drv.mem_alloc(queries.nbytes)
    d_scores= drv.mem_alloc(size_scores)
    d_self= drv.mem_alloc(self_idx.nbytes)
    d_idx=drv.mem_alloc(out_idx.nbytes)
    d_val =drv.mem_alloc(out_val.nbytes)

    drv.memcpy_htod(d_corp, corpus)
    drv.memcpy_htod(d_q, queries)
    drv.memcpy_htod(d_self, self_idx)


    dBlock = (BLOCK, BLOCK, 1)
    dimGrid = ((N + BLOCK - 1) // BLOCK, (Q + BLOCK - 1) // BLOCK)

    # [REF: Lecture 9 Slide 31 - CUDA event timer]
    myTimerStart, myTimerStop = drv.Event(), drv.Event()
    myTimerStart.record()


    cosine_sim(d_corp, d_q, d_scores, np.int32(N), np.int32(Q), np.int32(D),
               block=dBlock, grid=dimGrid)
    find_topk(d_scores, d_self, d_idx, d_val, np.int32(N), np.int32(Q), np.int32(K),
              block=(64, 1, 1), grid=((Q + 63) // 64, 1))

    myTimerStop.record()
    myTimerStop.synchronize()       
    t_gpu= myTimerStart.time_till(myTimerStop)/1000.0  

    # [REF: Lecture 9 Slide 17 - cudaMemcpy(..., cudaMemcpyDeviceToHost)]
    drv.memcpy_dtoh(out_idx,d_idx)
    drv.memcpy_dtoh(out_val,d_val)

    # [REF: Lecture 9 Slide 17 - cudaFree]
    d_corp.free();d_q.free(); d_scores.free()
    d_self.free();d_idx.free(); d_val.free()

    return out_idx, out_val, t_gpu

def sev_name(score):                          
    if score<0:
        return "UNKNOWN"  
    elif score<4.0:
        return "LOW"
    elif score<7.0:
        return "MEDIUM"
    elif score<9.0:
        return "HIGH"
    else:
        return "CRITICAL"
#everything tied together
def main():
    comm=MPI.COMM_WORLD
    rank =comm.Get_rank()
    size=comm.Get_size()

    if rank== 0:
        subprocess.check_call(["gcc", "-O3", "-fopenmp", "-shared", "-fPIC", "-o", "libnvd.so", "omp.c", "-lm"])
    comm.Barrier()      
    lib = setup_omp()
    nthreads = int(os.environ["OMP_NUM_THREADS"])    # printed; OpenMP reads variabl)

    t0 = MPI.Wtime()
    chunks =None
    if rank==0:
        records = load_cves("nvd_files")
        chunks=[records[i::size] for i in range(size)]
    t_load =MPI.Wtime()-t0

    t0 =MPI.Wtime()
    local =comm.scatter(chunks, root=0)
    n =len(local)
    t_mpi =MPI.Wtime()-t0

    # Parse- TF-IDF Vectorize (OpenMP)
    enc = [r[2].encode("utf-8", "ignore") for r in local]
    off = np.zeros(n + 1, dtype=np.int64)
    off[1:] = np.cumsum([len(e) for e in enc])
    tf = np.zeros((n, DIM), dtype=np.float32)

    tomp =lib.build_tf(b"".join(enc), off, n, DIM, tf)
    df=(tf>0).sum(axis=0).astype(np.int32)       # frequency/bucket
    global_df = np.zeros(DIM,dtype=np.int32)
    comm.Allreduce(df, global_df,op=MPI.SUM)      
    total_docs= comm.allreduce(n,op=MPI.SUM)
    tomp+=lib.normalize_tfidf(tf,global_df,n,DIM, total_docs)

    #gather back to Rank 0 and Run CUDA Similarity
    gathered_tf=comm.gather(tf, root=0)
    gathered_meta=comm.gather([(r[0], r[1], r[3], r[4]) for r in local], root=0)
    if rank != 0: 
        return

    corp = np.vstack(gathered_tf)
    meta = [item for sub in gathered_meta for item in sub]
    qidx = np.linspace(0, len(corp)-1, min(QUERIES, len(corp))).astype(np.int64)
    top_idx,top_val,t_gpu =run_gpu(corp,qidx)

    # Print all results
    sev = Counter(sev_name(m[2]) for m in meta) 
    print(f"\nLoaded {len(corp)} CVEs | Ranks={size}, Threads={nthreads}")
    print("Severity:", dict(sev))
    print("Top Vendors:", Counter(v for m in meta for v in m[3].split(";") if v).most_common(5))
    print("\n Sample (Nearest Neighbors:")
    for i in range(3):
        matches = ", ".join(f"{meta[j][0]} ({s:.2f})" for j, s in zip(top_idx[i], top_val[i]))
        print(f" {meta[qidx[i]][0]} -> {matches}")
    print(f"\nTimings (s): Load={t_load:.3f} | MPI={t_mpi:.3f} | OpenMP={tomp:.3f} | CUDA={t_gpu:.3f}")

    import csv
    with open("results.csv", "a", newline="") as f:
        csv.writer(f).writerow([size, nthreads, len(corp), BLOCK, QUERIES, DIM,
                                round(t_load, 4), round(t_mpi, 4), round(tomp, 4), round(t_gpu, 4)])

if __name__ == "__main__":
    main()