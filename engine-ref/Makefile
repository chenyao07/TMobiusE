# E01 reference engines (independent of mobiuse-dist production path).
#   make build          # compile librefstream.so (same g++ as train_bin)
#   make align          # 2-epoch short align vs train_bin (init + loss + checkpoint)
#   make e01            # 76-epoch three-arm formal (requires align PASS)
#   make verify-engine  # ensure-lib + align (formal e76 is manual / make e01)

E01_GPU ?= 0
ALIGN_EPOCHS ?= 2

.PHONY: build ensure-lib align e01 verify-engine help

help:
	@echo "E01 engine-ref targets: build | align | e01 | verify-engine"
	@echo "  E01_GPU=$(E01_GPU) ALIGN_EPOCHS=$(ALIGN_EPOCHS)"

build:
	E01_GPU=$(E01_GPU) ./commands/build.sh

# Reuse build/librefstream.so only if BUILD_INFO gxx= matches current `g++ --version` (same as train_bin).
# Force rebuild: make build && make align
ensure-lib:
	@cur=$$(g++ --version | head -1); \
	if [ -f build/librefstream.so ] && [ -f build/BUILD_INFO.txt ] \
		&& grep -qF "gxx=$$cur" build/BUILD_INFO.txt 2>/dev/null; then \
		echo "using existing build/librefstream.so ($$(grep '^gxx=' build/BUILD_INFO.txt))"; \
	else \
		echo "ensure-lib: rebuilding librefstream.so for current g++ ($$cur)"; \
		E01_GPU=$(E01_GPU) ./commands/build.sh; \
	fi

align: ensure-lib
	E01_GPU=$(E01_GPU) ./commands/align.sh $(ALIGN_EPOCHS)

e01: ensure-lib
	E01_GPU=$(E01_GPU) ./commands/run_e01.sh

# Short gate only: do not auto-run 76 epochs from verify-engine.
verify-engine: align
	@grep -q 'ALIGN PASS' results/align_e$(ALIGN_EPOCHS)/RESULT.txt
	@echo "verify-engine OK (align PASS). Formal 76-epoch: make e01 E01_GPU=$(E01_GPU)"
