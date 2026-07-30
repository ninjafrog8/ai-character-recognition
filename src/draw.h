#pragma once

#include "SDL3/SDL_render.h"
#include "neural_network.h"
#include <cstdint>

struct Renderer {
	SDL_Renderer *renderer;
	int width;
	int height;
};

inline void draw_grid(const std::span<const float, NUM_INPUTS> data, Renderer &renderer) {

	SDL_RenderClear(renderer.renderer);

	const float SIZE_WIDTH = renderer.width / static_cast<float>(GRID_SIZE);
	const float SIZE_HEIGHT = renderer.height / static_cast<float>(GRID_SIZE);

	int i = 0;
	for (int y = 0; y < GRID_SIZE; y++) {
		for (int x = 0; x < GRID_SIZE; x++) {
			uint8_t val = data[i] * 255;

			SDL_FRect rect = {x * SIZE_WIDTH, y * SIZE_HEIGHT, SIZE_WIDTH, SIZE_HEIGHT};
			SDL_SetRenderDrawColor(renderer.renderer, val, val, val, val);
			SDL_RenderFillRect(renderer.renderer, &rect);

			i++;
		}
	}

	SDL_RenderPresent(renderer.renderer);
}
