CC      ?= gcc
MPICC   ?= mpicc
CFLAGS  := -O3 -march=native -Wall -Wextra -std=c11

BIN_DIR ?= bin

SEQ_SRC := gol_seq.c
AI_SRC  := gol_mpi_ai.c
OPT_SRC := gol_mpi_opt.c

SEQ_BIN := $(BIN_DIR)/gol_seq
AI_BIN  := $(BIN_DIR)/gol_mpi_ai
OPT_BIN := $(BIN_DIR)/gol_mpi_opt

.PHONY: all seq ai opt verify clean

all: seq ai opt

seq: $(SEQ_BIN)
ai:  $(AI_BIN)
opt: $(OPT_BIN)

$(BIN_DIR):
	mkdir -p $(BIN_DIR)

$(SEQ_BIN): $(SEQ_SRC) | $(BIN_DIR)
	$(CC) $(CFLAGS) -o $@ $<

$(AI_BIN): $(AI_SRC) | $(BIN_DIR)
	$(MPICC) $(CFLAGS) -o $@ $<

$(OPT_BIN): $(OPT_SRC) | $(BIN_DIR)
	$(MPICC) $(CFLAGS) -o $@ $<

# Verificação rápida de corretude local (compara alive e hash contra gol_seq)
verify: all
	@echo "=== Checking glider (N=64, G=120) ==="
	@./$(SEQ_BIN) -n 64 -g 120 -p glider
	@mpirun -np 4 ./$(AI_BIN) -n 64 -g 120 -p glider
	@mpirun -np 4 ./$(OPT_BIN) -n 64 -g 120 -p glider
	@echo "=== Checking random non-multiple of 64 (N=515, G=50) ==="
	@./$(SEQ_BIN) -n 515 -g 50 -s 42 -d 0.30 -p random
	@mpirun -np 4 ./$(AI_BIN) -n 515 -g 50 -s 42 -d 0.30 -p random
	@mpirun -np 4 ./$(OPT_BIN) -n 515 -g 50 -s 42 -d 0.30 -p random

clean:
	rm -rf $(BIN_DIR)