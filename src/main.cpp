#include "SDL3/SDL_render.h"
#include "SDL3/SDL_video.h"
#include "draw.h"
#include "io.h"
#include "neural_network.h"
#include "train.h"
#include <SDL3/SDL.h>
#include <iostream>
#include <memory.h>

int main(int argc, char *argv[]) {

	int width = 320;
	int height = 320;

	std::unique_ptr<SDL_Window, decltype(&SDL_DestroyWindow)>
	    window{nullptr, SDL_DestroyWindow};
	std::unique_ptr<SDL_Renderer, decltype(&SDL_DestroyRenderer)> renderer{nullptr, SDL_DestroyRenderer};

	{
		SDL_Window *w;
		SDL_Renderer *r;

		if (!SDL_CreateWindowAndRenderer("Window", width, height, SDL_WINDOW_RESIZABLE, &w, &r)) {
			std::cout << "Window/Renderer creation fail: " << SDL_GetError() << "\n";
			return 1;
		}
		window.reset(w);
		renderer.reset(r);
	}

	Renderer r = {
	    renderer.get(),
	    width,
	    height,
	};

	NeuralNetwork nn = NeuralNetwork{};
	load(nn);

	nn.print_current_network();

	std::array<float, NUM_INPUTS> inp = {};

	for (int i = 0; i < inp.size(); i++) {
		inp[i] = 1.0f;
	}

	// for (int i = 0; i < 100; i++) {
	//
	// 	for (float x : nn.feed(inp)) {
	// 		std::cout << x << " ";
	// 	}
	// 	std::cout << "\n";
	//
	// 	std::array<float, NUM_OUTPUTS> outcome = nn.feed(inp);
	//
	// 	train_classification(4, outcome, nn);
	//
	// 	draw_grid(inp, r);
	// 	// nn.print_current_network();
	// }
	//
	// save(nn);

	for (float x : nn.feed(inp)) {
		std::cout << x << " ";
	}

	while (true) {

		SDL_GetWindowSizeInPixels(window.get(), &r.width, &r.height);

		draw_grid(inp, r);

		SDL_Event event;
		SDL_AppResult result;

		while (SDL_PollEvent(&event)) {
			if (event.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED) {
				return 0;
			}
		}
	}
}
