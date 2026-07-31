.PHONY: all reload build rebuild run clean force-clean

BUILD_DIR = build
EXE_PATH = $(BUILD_DIR)/bin/application.exe

TRAIN_PATH = $(BUILD_DIR)/bin/run_train.exe
SDL_DIR = "C:/Users/tomas/dev-26-4-26/SDL"
DATASET_DIR = "C:/Users/tomas/Downloads/archive (1)/mnist_train.csv"

all: build

reload:
	cmake -G Ninja \
		-DCMAKE_PREFIX_PATH=$(SDL_DIR) \
		-DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
		-DCMAKE_BUILD_TYPE=Debug -B $(BUILD_DIR)

build:
	cmake --build $(BUILD_DIR)

rebuild: clean reload build

run:
	$(EXE_PATH)

train:
	$(TRAIN_PATH) $(DATASET_DIR)

clean:
	ninja -C $(BUILD_DIR) -t clean

force-clean:
	cmake -E remove_directory $(BUILD_DIR)
