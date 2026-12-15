#!/bin/bash
#SBATCH --job-name=gol_bench
#SBATCH --partition=hype
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=20
#SBATCH --exclusive
#SBATCH --time=02:00:00
#SBATCH --output=results/logs/%x_%j.out
#SBATCH --error=results/logs/%x_%j.err

set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
mkdir -p results/raw results/logs

# --- Parâmetros configuráveis via --export no sbatch ---
VERSIONS="${VERSIONS:-seq mpi_ai mpi_opt}"
CASES="${CASES:-2048:500 4096:500 8192:500 16384:200}"
PROCS_LIST="${PROCS_LIST:-1 2 4 8 16 20}"
REPS="${REPS:-5}"
SEED="${SEED:-42}"
DENSITY="${DENSITY:-0.30}"
PATTERN="${PATTERN:-random}"
TAG="${TAG:-nodes${SLURM_JOB_NUM_NODES}}"

# Flags de rede recomendadas na documentação do PCAD (partição hype)
MPI_MCA_FLAGS="${MPI_MCA_FLAGS:---mca btl ^openib --mca btl_tcp_if_include eno1}"
# Bind em núcleo físico evita migração entre os dois sockets Xeon;
# caso teste >20 processos por nó (HT), o script alterna para hwthread.
CORES_PER_NODE="${CORES_PER_NODE:-20}"

# Binários compilados em diretório no NFS exclusivo deste job (evita colisão entre jobs)
BUILD_DIR="$SLURM_SUBMIT_DIR/bin_job_${SLURM_JOB_ID}"
TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/gol_mf_${SLURM_JOB_ID}_XXXX")"
cleanup() {
    rm -rf "$BUILD_DIR" "$TMP_DIR"
}
trap cleanup EXIT

echo "============================================================"
echo "Job ID      : $SLURM_JOB_ID"
echo "Partition   : $SLURM_JOB_PARTITION"
echo "Nodes ($SLURM_JOB_NUM_NODES)   : $SLURM_JOB_NODELIST"
echo "Host master : $(hostname)"
echo "Versions    : $VERSIONS"
echo "Cases (N:G) : $CASES"
echo "Procs list  : $PROCS_LIST"
echo "Repetitions : $REPS"
echo "============================================================"
lscpu | grep -E "Model name|Socket|Core|Thread|L1d|L2|L3|Flags" || true
mpicc --version | head -n 1 || true
mpirun --version | head -n 1 || true
echo "============================================================"

# Compila no nó de computação (hype) com -march=native
for v in $VERSIONS; do
    case "$v" in
        seq)     make BIN_DIR="$BUILD_DIR" seq ;;
        mpi_ai)  make BIN_DIR="$BUILD_DIR" ai ;;
        mpi_opt) make BIN_DIR="$BUILD_DIR" opt ;;
        *)
            echo "Erro: versão desconhecida '$v'" >&2
            exit 1
            ;;
    esac
done

# Extrai lista ordenada dos nós alocados
mapfile -t ALLOC_NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
NUM_NODES="${#ALLOC_NODES[@]}"
NODELIST_STR="$(IFS=+; echo "${ALLOC_NODES[*]}")"

OUT_CSV="results/raw/${TAG}_job${SLURM_JOB_ID}.csv"
echo "job_id,nodes,nodelist,version,procs,procs_per_node,n,gens,seed,density,pattern,rep,time_s,gcells_s,alive,hash" > "$OUT_CSV"

# Gera machinefile distribuindo P processos em blocos contíguos entre os NUM_NODES nós
build_machinefile() {
    local total_p="$1"
    local mf_path="$2"
    : > "$mf_path"

    local base=$(( total_p / NUM_NODES ))
    local rem=$(( total_p % NUM_NODES ))

    for idx in "${!ALLOC_NODES[@]}"; do
        local count="$base"
        if (( idx < rem )); then
            count=$(( count + 1 ))
        fi
        for (( c = 0; c < count; c++ )); do
            echo "${ALLOC_NODES[$idx]}" >> "$mf_path"
        done
    done
}

# Extrai campos da linha de saída padrão e anexa ao CSV bruto
parse_and_record() {
    local line="$1"
    local version="$2"
    local procs="$3"
    local ppn="$4"
    local n="$5"
    local gens="$6"
    local rep="$7"

    local time_s gcells_s alive hash
    time_s="$(echo "$line"   | sed -n 's/.*time_s=\([^ ]*\).*/\1/p')"
    gcells_s="$(echo "$line" | sed -n 's/.*gcells_s=\([^ ]*\).*/\1/p')"
    alive="$(echo "$line"    | sed -n 's/.*alive=\([^ ]*\).*/\1/p')"
    hash="$(echo "$line"     | sed -n 's/.*hash=\([^ ]*\).*/\1/p')"

    if [[ -z "$time_s" || -z "$hash" ]]; then
        echo "ERRO ao interpretar saída: $line" >&2
        exit 1
    fi

    echo "${SLURM_JOB_ID},${NUM_NODES},${NODELIST_STR},${version},${procs},${ppn},${n},${gens},${SEED},${DENSITY},${PATTERN},${rep},${time_s},${gcells_s},${alive},${hash}" >> "$OUT_CSV"
}

for spec in $CASES; do
    N="${spec%%:*}"
    G="${spec##*:}"

    # 1) Versão sequencial (apenas quando explicitamente incluída em VERSIONS e 1 nó)
    if [[ " $VERSIONS " == *" seq "* && "$NUM_NODES" -eq 1 ]]; then
        echo "[SEQ] N=${N} G=${G} (${REPS} reps)"
        # Warmup curto não gravado para estabilizar cache/frequência
        "$BUILD_DIR/gol_seq" -n 512 -g 20 -s "$SEED" -d "$DENSITY" -p "$PATTERN" > /dev/null
        for (( rep = 1; rep <= REPS; rep++ )); do
            line="$("$BUILD_DIR/gol_seq" -n "$N" -g "$G" -s "$SEED" -d "$DENSITY" -p "$PATTERN")"
            echo "  rep ${rep}: $line"
            parse_and_record "$line" "seq" 1 1 "$N" "$G" "$rep"
        done
    fi

    # 2) Versões MPI
    for v in $VERSIONS; do
        [[ "$v" == "seq" ]] && continue
        BIN="$BUILD_DIR/gol_${v}"

        for P in $PROCS_LIST; do
            # Em jobs multi-nó, pula P < NUM_NODES para não deixar nós ociosos
            if (( P < NUM_NODES )); then
                continue
            fi

            PPN=$(( (P + NUM_NODES - 1) / NUM_NODES ))
            MF="$TMP_DIR/machinefile_p${P}"
            build_machinefile "$P" "$MF"

            if (( PPN <= CORES_PER_NODE )); then
                BIND_FLAG="--bind-to core"
            else
                BIND_FLAG="--bind-to hwthread"
            fi

            echo "[${v}] nodes=${NUM_NODES} P=${P} (max ${PPN}/node) N=${N} G=${G} (${REPS} reps)"

            # Warmup MPI leve (inicializa conexões TCP/SHM antes da 1ª medição)
            mpirun $MPI_MCA_FLAGS $BIND_FLAG -np "$P" -machinefile "$MF" \
                "$BIN" -n 512 -g 10 -s "$SEED" -d "$DENSITY" -p "$PATTERN" > /dev/null

            for (( rep = 1; rep <= REPS; rep++ )); do
                line="$(mpirun $MPI_MCA_FLAGS $BIND_FLAG -np "$P" -machinefile "$MF" \
                    "$BIN" -n "$N" -g "$G" -s "$SEED" -d "$DENSITY" -p "$PATTERN")"
                echo "  rep ${rep}: $line"
                parse_and_record "$line" "$v" "$P" "$PPN" "$N" "$G" "$rep"
            done
        done
    done
done

echo "Concluído! Dados brutos salvos em: $OUT_CSV"