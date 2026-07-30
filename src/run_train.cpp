
#include "SDL3/SDL_render.h"
#include "SDL3/SDL_video.h"
#include "draw.h"
#include "io.h"
#include "neural_network.h"
#include "train.h"
#include <SDL3/SDL.h>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <memory.h>
#include <string>

int process(SDL_Window *window, Renderer &r, const std::span<const float, NUM_INPUTS> inp) {

	SDL_GetWindowSizeInPixels(window, &r.width, &r.height);

	draw_grid(inp, r);

	SDL_Event event;
	SDL_AppResult result;

	while (SDL_PollEvent(&event)) {
		if (event.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED) {
			return 1;
		}
	}
	return 0;
}

constexpr int OUTPUT = 2;

void train_case(float answer, const std::span<const float, NUM_INPUTS> inp, NeuralNetwork &nn, Renderer &renderer, SDL_Window *window) {

	std::array<float, NUM_OUTPUTS> outcome = nn.feed(inp);

	float max_x = 0.0f;
	int predicted_answer = -1;
	for (int i = 0; i < NUM_OUTPUTS; i++) {
		float x = outcome[i];
		if (OUTPUT >= 1) {
			std::cout << x << " ";
		}
		if (x > max_x) {
			max_x = x;
			predicted_answer = i;
		}
	}

	if (OUTPUT >= 1) {
		std::cout << " # guessed " << predicted_answer << " but was " << answer << "\n";
	}

	train_classification(answer, outcome, nn);

	if (OUTPUT >= 2) {
		// process(window, renderer, inp);
		draw_grid(inp, renderer);
	}
}

int main(int argc, char *argv[]) {

	std::string path = argv[1];
	std::cout << "Opening " << path << "...\n";

	int width = 960;
	int height = 960;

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

	std::ifstream file(path);

	if (!file.is_open()) {
		throw std::runtime_error("Could not open file: " + path);
	}

	std::string value;
	std::getline(file, value);

	std::vector<uint8_t> answers{};
	std::vector<float> input{};
	input.reserve(NUM_INPUTS * 60000);
	answers.reserve(60000);

	std::string line;
	std::cout << "loading...\n";

	while (std::getline(file, line)) {
		std::stringstream line_stream(line);
		std::string cell;

		uint8_t answer;
		if (std::getline(line_stream, cell, ',')) {
			answer = static_cast<uint8_t>(std::stoi(cell));
			answers.push_back(answer);
		}

		// input.resize(0);
		while (std::getline(line_stream, cell, ',')) {
			input.push_back(std::stof(cell) / 255.0f);
		}

		// const std::span<const float, NUM_INPUTS> inp = std::span<const float, NUM_INPUTS>{input.begin(), input.begin() + NUM_INPUTS};
		// train_case(answer, inp, nn, r, window.get());
	}

	std::cout << "Loaded " << answers.size() << " samples.\n";

	// const std::span<const float, NUM_INPUTS> inp = std::span<const float, NUM_INPUTS>{input.begin(), input.begin() + NUM_INPUTS};
	std::span<const float, NUM_INPUTS> inp = std::span<const float, NUM_INPUTS>{input.begin(), input.begin() + NUM_INPUTS};
	for (int i = 0; i < 6000; i++) {
		float answer = answers[i];
		inp = std::span<const float, NUM_INPUTS>{input.begin() + i * NUM_INPUTS, input.begin() + (i + 1) * NUM_INPUTS};

		train_case(answer, inp, nn, r, window.get());
	}

	nn.print_current_network();
	save(nn);

	while (true) {
		if (process(window.get(), r, inp)) {
			return 0;
		}
	}
}
