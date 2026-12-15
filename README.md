# Trabalho 3 de Programação Paralela, paralelização MPI: do Jogo da Vida de Conway

Implementação, otimização e avaliação experimental do **Jogo da Vida de Conway** (regra padrão B3/S23 em grade toroidal $N \times N$) utilizando **MPI** na partição `hype` do cluster **PCAD (INF/UFRGS)**.

## Estrutura do projeto

```text
.
├── Makefile
├── README.md
├── prompts.txt               # Ferramenta de IA e prompts usados em gol_mpi_ai.c
├── gol_seq.c                 # Versão sequencial de referência
├── gol_mpi_ai.c              # Versão paralela MPI gerada por IA
├── gol_mpi_opt.c             # Versão paralela MPI otimizada
├── scripts/
│   ├── run_bench.slurm       # Script Slurm reutilizável (compila, executa e coleta CSV)
│   ├── submit_all.sh         # Submete toda a bateria experimental (1, 2 e 4 nós)
│   └── summarize.py          # Valida checksums e consolida estatísticas em CSV
├── results/
│   ├── raw/                  # Dados brutos coletados no PCAD (*.csv)
│   ├── logs/                 # Saídas .out/.err geradas pelo Slurm
│   └── summary.csv           # Estatísticas consolidadas (média, DP, speedup, ganho)
└── relatorio.pdf             # Relatório técnico final
```

## Ambiente experimental (PCAD — partição `hype`)

* **Nós:** `hype[1-5]`
* **CPU por nó:** 2 × Intel Xeon E5-2650 v3 @ 2,3 GHz (20 núcleos físicos / 40 threads, suporte a AVX2)
* **Memória por nó:** 128 GB DDR4
* **Software:** Debian Linux, Slurm e OpenMPI (`mpicc` / `mpirun`)

## Compilação

Todas as versões são compiladas com o mesmo conjunto de flags (`-O3 -march=native -Wall -Wextra -std=c11`):

```bash
make all
```

Os binários são gerados em `bin/` (`bin/gol_seq`, `bin/gol_mpi_ai` e `bin/gol_mpi_opt`). Também é possível compilar cada alvo separadamente:

```bash
make seq
make ai
make opt
```

> **Observação no PCAD:** para que `-march=native` gere instruções específicas dos nós da partição `hype` (e para evitar carga no *frontend*), a compilação dos experimentos é feita automaticamente dentro do próprio nó alocado pelo `scripts/run_bench.slurm`.

## Execução manual e opções de linha de comando

As três implementações compartilham a mesma interface principal:

```text
-n, --size <N>        Dimensão da grade quadrada N x N (padrão: 4096)
-g, --gens <G>        Número de gerações (padrão: 200)
-s, --seed <S>        Semente determinística da inicialização (padrão: 42)
-d, --density <D>     Densidade inicial de células vivas em [0, 1] (padrão: 0.30)
-p, --pattern <nome>  Padrão inicial: random | glider (padrão: random)
```

Exemplos de execução direta:

```bash
# Sequencial
./bin/gol_seq -n 4096 -g 500 -s 42 -d 0.30 -p random

# MPI (versão da IA e versão otimizada)
mpirun -np 8 ./bin/gol_mpi_ai  -n 4096 -g 500 -s 42 -d 0.30 -p random
mpirun -np 8 ./bin/gol_mpi_opt -n 4096 -g 500 -s 42 -d 0.30 -p random
```

## Validação de corretude

O estado inicial é gerado de forma determinística por coordenada global (`SplitMix64`). Ao término da simulação, cada versão calcula:

* `alive`: total global de células vivas (reduzido com `MPI_SUM`);
* `hash`: checksum XOR de 64 bits sobre as coordenadas globais das células vivas (reduzido com `MPI_BXOR`).

Como soma e XOR são comutativos e associativos, qualquer decomposição MPI correta produz os mesmos valores de `alive` e `hash` da versão sequencial. Para um teste local rápido (incluindo `glider` e grade com $N$ não múltiplo de 64):

```bash
make verify
```

## Reprodução dos experimentos no PCAD (Slurm)

### 1. Preparação e verificação da fila

No diretório raiz do projeto no PCAD, garanta permissão de execução aos scripts e verifique a disponibilidade dos nós da partição `hype`:

```bash
chmod +x scripts/submit_all.sh scripts/run_bench.slurm scripts/summarize.py
sinfo -p hype
squeue -p hype
```

### 2. Teste rápido (*smoke test*) — opcional

Antes de disparar a bateria completa, é possível validar compilação, comunicação MPI e equivalência de checksums em poucos minutos:

```bash
# 1 nó (sequencial + MPI)
sbatch \
  --job-name=gol_smoke1 \
  --partition=hype \
  --nodes=1 \
  --ntasks-per-node=20 \
  --exclusive \
  --time=00:10:00 \
  --export=ALL,TAG=smoke1,VERSIONS="seq mpi_ai mpi_opt",PROCS_LIST="1 4 20",CASES="515:50 2048:100",REPS=2 \
  scripts/run_bench.slurm

# 2 nós (validação de comunicação inter-nó)
sbatch \
  --job-name=gol_smoke2 \
  --partition=hype \
  --nodes=2 \
  --ntasks-per-node=20 \
  --exclusive \
  --time=00:10:00 \
  --export=ALL,TAG=smoke2,VERSIONS="mpi_ai mpi_opt",PROCS_LIST="2 8 40",CASES="2048:100",REPS=1 \
  scripts/run_bench.slurm
```

Ao final, confira os logs em `results/logs/` e valide os checksums com:

```bash
python3 scripts/summarize.py "results/raw/smoke*.csv" results/smoke_summary.csv
```

### 3. Bateria experimental completa

Submete os três jobs principais em nós exclusivos (`--exclusive`), com 5 repetições por configuração, variando tamanhos de entrada (`2048:500`, `4096:500`, `8192:500`, `16384:200`), número de processos MPI e alocação em 1, 2 e 4 nós:

```bash
./scripts/submit_all.sh
```

Acompanhe a fila e os logs com:

```bash
squeue -u "$USER"
```

Os scripts permitem sobrescrever parâmetros via variáveis de ambiente, por exemplo:

```bash
CASES="4096:500 8192:500" REPS=5 ./scripts/submit_all.sh
```

### 4. Ajuste de interface de rede (se necessário)

Por padrão, o `scripts/run_bench.slurm` segue a configuração recomendada para a partição `hype` (`--mca btl ^openib --mca btl_tcp_if_include eno1`) e fixa processos em núcleos físicos (`--bind-to core`). Caso a interface de rede ativa nos nós seja diferente de `eno1`, verifique o nome com:

```bash
srun -p hype -N 1 ip -o -4 addr
```

e sobrescreva `MPI_MCA_FLAGS` na submissão, por exemplo:

```bash
MPI_MCA_FLAGS="--mca btl ^openib --mca btl_tcp_if_include <interface>" ./scripts/submit_all.sh
```

## Dados brutos e consolidação

Cada job grava os dados brutos em `results/raw/<TAG>_job<ID>.csv` com o seguinte cabeçalho:

```text
job_id,nodes,nodelist,version,procs,procs_per_node,n,gens,seed,density,pattern,rep,time_s,gcells_s,alive,hash
```

* `time_s`: tempo de parede (em segundos) exclusivo do laço de `G` gerações (sem inicialização nem checksum), sincronizado com `MPI_Barrier` antes e depois da região medida nas versões MPI.
* `gcells_s`: vazão em bilhões de atualizações de células por segundo ($N^2 \cdot G / (\text{time\_s} \cdot 10^9)$).

Para verificar a equivalência de todos os checksums coletados e gerar `results/summary.csv` (com média, desvio padrão amostral, mínimo, máximo, *speedup* em relação a `seq` e ganho de `mpi_opt` sobre `mpi_ai`):

```bash
python3 scripts/summarize.py
```