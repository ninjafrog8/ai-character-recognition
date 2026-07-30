#pragma once

#include "math.h"
#include <array>
#include <cassert>
#include <cstddef>
#include <iostream>
#include <span>
#include <stdexcept>
#include <vector>

enum ActivationFunction {
	None,
	ReLU,
	SoftMax
};

constexpr size_t GRID_SIZE = 28;
constexpr size_t NUM_INPUTS = GRID_SIZE * GRID_SIZE;
constexpr size_t NUM_HIDDEN_LAYERS = 2;
constexpr std::array<size_t, NUM_HIDDEN_LAYERS> HIDDEN_LAYER_WIDTHS = {
    128,
    64};
constexpr size_t NUM_OUTPUTS = 10;

constexpr std::array<size_t, NUM_HIDDEN_LAYERS + 2> GET_LAYER_WIDTHS() {
	std::array<size_t, NUM_HIDDEN_LAYERS + 2> widths;

	widths[0] = NUM_INPUTS;
	for (size_t i = 0; i < NUM_HIDDEN_LAYERS; ++i) {
		widths[i + 1] = HIDDEN_LAYER_WIDTHS[i];
	}
	widths[NUM_HIDDEN_LAYERS + 1] = NUM_OUTPUTS;
	return widths;
}

struct Node {
	std::vector<float> weights;
	float bias;
	float raw_output;
	float output;
	float error_delta;

	float feed_raw(const std::span<const float> input) {

		if (input.size() != weights.size()) {
			throw new std::length_error("Input size does not match weight size");
		}

		float sum = bias;
		for (int i = 0; i < input.size(); i++) {
			sum += weights[i] * input[i];
		}

		raw_output = sum;
		return sum;
	}
};

struct Layer {
	std::vector<Node> nodes{};
	ActivationFunction activation_function;

	Layer() = default;
	Layer(ActivationFunction activation_function, size_t layer_number) : activation_function(activation_function) {

		size_t width = GET_LAYER_WIDTHS()[layer_number];
		size_t previous_width = GET_LAYER_WIDTHS()[layer_number - 1];

		nodes.resize(width);
		for (Node &node : nodes) {
			node.bias = 0.01f;
			node.weights.resize(previous_width);
			for (float &w : node.weights) {
				w = (math::randf() * 0.087f * 2.0f) - 0.087f;
			}
		}
	}

	std::vector<float> feed(const std::span<const float> input) {
		std::vector<float> output{};
		for (Node &node : nodes) {
			output.push_back(node.feed_raw(input));
		}

		switch (activation_function) {
		case ActivationFunction::None:
			break;
		case ActivationFunction::SoftMax:
			math::softmax(output);
			break;
		case ActivationFunction::ReLU:
			for (float &x : output) {
				x = math::relu(x);
			}
			break;
		}
		for (size_t i = 0; i < nodes.size(); i++) {
			nodes[i].output = output[i];
		}

		return output;
	}
};

struct NeuralNetwork {
	std::array<float, NUM_INPUTS> input{};
	std::array<Layer, NUM_HIDDEN_LAYERS + 1> layers{};

	NeuralNetwork() {
		for (size_t i = 0; i < NUM_HIDDEN_LAYERS; i++) {
			layers[i] = Layer{
			    ActivationFunction::ReLU,
			    i + 1};
		}

		layers[NUM_HIDDEN_LAYERS] = Layer{
		    ActivationFunction::SoftMax,
		    NUM_HIDDEN_LAYERS + 1};
	};

	void print_current_network() {
		std::cout << "biases\n";
		for (size_t i = 0; i < layers.size(); i++) {

			for (Node &node : layers[i].nodes) {
				std::cout << node.bias << " ";
			}
			std::cout << "\n\n";
		}

		std::cout << "weights (for first node of each layer) \n";
		for (size_t i = 0; i < layers.size(); i++) {

			for (const float w : layers[i].nodes[0].weights) {
				std::cout << w << " ";
			}
			std::cout << "\n\n";
		}
	}

	std::array<float, NUM_OUTPUTS> feed(const std::span<const float, NUM_INPUTS> input_view) {
		std::copy(input_view.begin(), input_view.end(), input.begin());

		std::vector<float> last_output = layers[0].feed(input_view);
		for (size_t i = 1; i < layers.size(); i++) {
			last_output = layers[i].feed(last_output);
		}
		std::array<float, NUM_OUTPUTS> out;
		for (int i = 0; i < last_output.size(); i++) {
			out[i] = last_output[i];
		}
		return out;
	}
};
