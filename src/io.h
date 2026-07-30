#pragma once

#include "SDL3/SDL_error.h"
#include <SDL3/SDL_filesystem.h>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

#include "neural_network.h"

const std::string ORG_NAME = "tomasmulvihill";
const std::string APP_NAME = "ai-character-recognition";
const int SAVE_NUMBER = 0;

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

// note - this will not save state such as error deltas, last input, etc. Only save it after finished with any data
inline void save(const NeuralNetwork &nn) {
	std::filesystem::path save_path = get_app_data_dir() / ("sim_save" + std::to_string(SAVE_NUMBER) + ".dat");
	std::ofstream save_file(save_path, std::ios::binary);

	if (!save_file.is_open()) {
		throw std::runtime_error("Unable to open save file for writing");
	}

	for (const Layer &layer : nn.layers) {
		for (const Node &node : layer.nodes) {
			save_file.write(reinterpret_cast<const char *>(&node.bias), sizeof(float));
			for (float w : node.weights) {
				save_file.write(reinterpret_cast<const char *>(&w), sizeof(float));
			}
		}
	}
}

// note - this will not load in state such as error deltas, last input, etc.
inline void load(NeuralNetwork &nn) {
	std::filesystem::path save_path = get_app_data_dir() / ("sim_save" + std::to_string(SAVE_NUMBER) + ".dat");
	std::ifstream save_file(save_path, std::ios::binary);

	if (!save_file.is_open()) {
		throw std::runtime_error("Unable to read save file");
	}

	for (Layer &layer : nn.layers) {
		for (Node &node : layer.nodes) {
			save_file.read(reinterpret_cast<char *>(&node.bias), sizeof(float));
			for (float &w : node.weights) {
				save_file.read(reinterpret_cast<char *>(&w), sizeof(float));
			}
		}
	}
}
