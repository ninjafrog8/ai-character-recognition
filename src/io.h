#pragma once

#include "SDL3/SDL_error.h"
#include <SDL3/SDL_filesystem.h>
#include <array>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>

const std::string ORG_NAME = "tomasmulvihill";
const std::string APP_NAME = "ai-character-recognition";

inline std::filesystem::path get_app_data_dir() {
	char *raw_path = SDL_GetPrefPath(ORG_NAME.c_str(), APP_NAME.c_str());

	if (raw_path == nullptr) {
		std::string err = "Failed to get app path: ";
		err += SDL_GetError();
		throw std::runtime_error(err);
	}

	std::filesystem::path path = raw_path;
	std::filesystem::create_directories(path);
	SDL_free(raw_path);

	return path;
}

#include "neural_network.h"

#include <fstream>
#include <iostream>
#include <string>

const int SAVE_NUMBER = 0;

struct NN_MemorySize {
	size_t weight_size;
	size_t bias_size;
};

// note - this will not save state such as error deltas, last input, etc. Only save it after finished with any data
constexpr NN_MemorySize MEMORY_SIZE() {
	size_t weight_number = 0;
	size_t bias_number = 0;

	for (int i = 0; i < NUM_HIDDEN_LAYERS + 1; i++) {
		size_t previous_width = GET_LAYER_WIDTHS()[i];
		size_t layer_width = GET_LAYER_WIDTHS()[i + 1];

		bias_number += layer_width;
		weight_number += previous_width * layer_width;
	}

	return NN_MemorySize{weight_number * sizeof(float), bias_number * sizeof(float)};
}

constexpr size_t BYTES() {
	return MEMORY_SIZE().bias_size + MEMORY_SIZE().weight_size;
}

inline void save(NeuralNetwork &nn) {

	std::filesystem::path app_path = get_app_data_dir();

	std::filesystem::path save_path = app_path / ("sim_save" + std::to_string(SAVE_NUMBER) + ".dat");

	std::ofstream save_file(save_path, std::ios::binary);

	if (!save_file.is_open()) {
		throw std::runtime_error("Unable to read save file");
	}

	std::array<uint8_t, MEMORY_SIZE().bias_size> bias;
	std::array<uint8_t, MEMORY_SIZE().weight_size> weights;

	size_t bias_pointer = 0;
	size_t weight_pointer = 0;

	for (int i = 0; i < NUM_HIDDEN_LAYERS + 1; i++) {

		for (Node &node : nn.layers[i].nodes) {
			bias[bias_pointer] = node.bias;
			bias_pointer++;

			for (float w : node.weights) {
				weights[weight_pointer] = w;
				weight_pointer++;
			}
		}
	}

	save_file.write(reinterpret_cast<const char *>(&bias), sizeof(bias));
	save_file.write(reinterpret_cast<const char *>(&weights), sizeof(weights));
}

// note - this will not load in state such as error deltas, last input, etc.
inline void load(NeuralNetwork &nn) {

	std::filesystem::path app_path = get_app_data_dir();

	std::filesystem::path save_path = app_path / ("sim_save" + std::to_string(SAVE_NUMBER) + ".dat");

	std::ifstream save_file(save_path, std::ios::binary);
	if (!save_file.is_open()) {
		throw std::runtime_error("Unable to read save file");
	}

	std::array<uint8_t, MEMORY_SIZE().bias_size> bias;
	std::array<uint8_t, MEMORY_SIZE().weight_size> weights;

	size_t bias_pointer = 0;
	size_t weight_pointer = 0;

	save_file.read(reinterpret_cast<char *>(&bias), sizeof(bias));
	save_file.read(reinterpret_cast<char *>(&weights), sizeof(weights));

	for (int i = 0; i < NUM_HIDDEN_LAYERS + 1; i++) {
		for (Node &node : nn.layers[i].nodes) {
			node.bias = (float)bias[bias_pointer];
			bias_pointer += sizeof(float);

			for (float &w : node.weights) {
				w = (float)weights[weight_pointer];
				weight_pointer += sizeof(float);
			}
		}
	}
}
