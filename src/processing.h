#include "neural_network.h"
#include <algorithm>
#include <array>
#include <cmath>

inline void preprocess_grid(const std::span<float, NUM_INPUTS> input) {
	// blur
	std::array<float, NUM_INPUTS> buffer = {};

	std::copy(input.begin(), input.end(), buffer.begin());

	for (int y = 0; y < GRID_SIZE; y++) {
		for (int x = 0; x < GRID_SIZE; x++) {
			int neighbours = 0;
			float sum_strength = 0.0f;
			for (int dy = -1; dy < 2; dy++) {
				for (int dx = -1; dx < 2; dx++) {
					float py = y + dy;
					float px = x + dx;
					if (0 <= px && px < GRID_SIZE && 0 <= py && py < GRID_SIZE) {
						neighbours++;
						sum_strength += buffer[py * GRID_SIZE + px];
					}
				}
			}
			input[y * GRID_SIZE + x] = sum_strength / (float)neighbours;
		}
	}

	// centering
	float total_mass = 0.0f;
	float center_x = 0.0f;
	float center_y = 0.0f;

	for (int y = 0; y < GRID_SIZE; y++) {
		for (int x = 0; x < GRID_SIZE; x++) {
			float value = input[y * GRID_SIZE + x];
			total_mass += value;
			center_x += x * value;
			center_y += y * value;
		}
	}

	if (total_mass <= 0.01f) {
		return;
	}

	center_x = center_x / total_mass;
	center_y = center_y / total_mass;

	float target_x = (float)GRID_SIZE / 2.0f;
	float target_y = target_x;

	int offset_x = std::round(target_x - center_x);
	int offset_y = std::round(target_y - center_y);

	buffer = {};
	for (int y = 0; y < GRID_SIZE; y++) {
		for (int x = 0; x < GRID_SIZE; x++) {
			float value = input[y * GRID_SIZE + x];
			int new_x = x + offset_x;
			int new_y = y + offset_y;

			if (0 <= new_x && new_x < GRID_SIZE && 0 <= new_y && new_y < GRID_SIZE) {
				buffer[new_y * GRID_SIZE + new_x] = value;
			}
		}
	}

	std::copy(buffer.begin(), buffer.end(), input.begin());
}
