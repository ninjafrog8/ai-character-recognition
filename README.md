# Digit classification neural network
#### Video Demo: TODO
#### Description

##### Why I built this 

I have always wanted to understand neural networks at a lower level - I thought this would be a very good project as digit recognition has commonly been done before - it would be easy to find resources to consult if needed however it still holds some challenge, its visual and interesting (you can play with it) but also I thoguht it would be meaningful enough as digit recognition and classification problems in general are very useful yet representitive of neural networks
Digit classification has a good amount of depth, but I personally just thought it was cool to do something that uses images as an input (bigger input is cooler) as I really wanted to play with and explore how machines process images - having to view them as just a list of 1D numbers is so different for us - and I just think its interesting how complicated it is for a computer to analyse an image due to it being more unpredictable while something like that is intuitive for us

##### Intro
This project is an implementation of a 28x28 grayscale pixel digit classification neural network, written from scratch in C++ (without matrices)
It contains an executable for both training a neural network with a dataset and saving it, and an executable to load a model and try it out by letting you draw onto a window.  
It uses SDL to handle window creation, files, and input.

##### Files


neural_network.h
- this is the main file that defines neural network structs and constants used everywhere else, such as the input and output size but also the shape of the neural network.
- changing the constants would automatically let you create a different neural network

- the structs are Node, Layer, And NeuralNetwork
- it also holds an enum for the ActivationFunction type, which can be None, ReLU, and SoftMax but this could be expanded if needed

- possibly not the best organisation, this file also defines methods for doing the forward pass (3 methods, one version for each of node, layer, and network, thus decomposition is used to solve this problem at each stage)
- this network stores data also used for training - such as the last input, the error delta at each node in addition to the raw outcome (before the activation layer) and the real outcome (after going through the activation layer)


math.h
- this file defines the math functions used by this neural network. It could be expanded upon as well but at the moment the only two are ReLU (single input) and SoftMax (a full layer)

ReLU basically just returns x if x > 0 otherwise it returns 0
This is useful for the hidden layers and helps the neurons learn patterns more complicated than just a linear function
Softmax takes a group of inputs and outputs them as a probability, using a non liniear function (so it ensures they sum to one, and bigger numbers are bigger probabilities using a reasonable scale)

backpropogation.h
- this file breaks down backpropogation into a bunch of functions, but the final entry point is `backpropogate` which accepts a neural network and a list of error deltas (which are derived from comparing the prediction of a neural network to a correct answer), and will modify its weights and biases to suit this answer
(so essentially it will train itself from an answer)

the

train.h
This is just a helper specifically for backpropogating 'classication' networks (needed in the case of digit classification) which does the backpropogation step on a neural network, calculating the error deltas for you from a prediction by a neural network and the correct class (for example, digit '5')


run_train.cpp
An executable which will open a dataset fully, then train a new neural network on it and then quit

draw.h
A helper which will draw the neural network input (the image of the digit) using SDL, stretched to fill the whole window

io.h
A helper to open up the app data directory, and functions to save/load a neural network
This breaks if the network is of a different shape or different parameters

main.cpp
An executable to load a saved neural network and open up a canvas, allowing the user to draw digits onto it using left click. Pressing space will format the image (center it, and antialias it) and send it to the neural network, printing the output and prediction to the terminal.
R to clear the canvas and E to erase

processing.h
The helper which will format the data by centering it and antialiassing it.

##### Debated design decisions
- Memory
    - quickly concluded that I would need structs for Nodes, Layers, and then the whole Network (after breaking down what a neural network was made up of)

    - storing neural network layers as templates 
        - rejected because unneded complexity
    - storing neural network layers as fixed array memory, using a number to denote the length of it
        - rejected because it complicated constructors, made looping a bit harder 
        - and most importantly, wasted a lot of memory

    - so instead went with vector which does work on the heap but has a lot of existing methods and functions for working with it

    - debated whether to hardcode sizes and constants, work them in memory, but instead decided to just use constexpr
        - decided to use constexpr FUNCTIONS to combine hidden layer, and input size and output size constants to one array
            - because its useful to use them seperately (but maybe this could have been done backwards)

    - should I store the weights in seperate memory or inside the nodes - decided that easier for a node to just store the previous layer's nodes
    - had the good idea of storing activation layer as an enum - flexible and can just be extended where applicable so i wouldnt waste time on irrelevant activation functions
    
    - should I store the actiation functions implementations on the layer struct? Decided it was worth seperating on another file. Kept the math header dumb and there are only some methods which accept either only the value (like for ReLU) which is independent. SoftMax function is dependent on all the other nodes - not just the one node - so it accepts a view into the array of all the outputs of a layer

    - forward propogation
        - should I store the outputs inside the nodes - initially just used a function that returned an array of outputs of appropriate side, passed it as input to the next layer

        - a big one - should inputs be its own layer with activation function NONE? did store input 'LAYER SIZE' (number of nodes) in layer widths array  but not store an actual layer or list of nodes for it. I only pass an array of floats for inputs to the network but I don't store them as nodes on the network - this is because inputs do not have biases or any previous nodes to store weights for, and they do not have error deltas so nothing more is needed


- should I include the train method to automatically be for classification algorithms - decided to keep the core neural network general and expose a helper

- backpropogation required less decisions - it was mainly figuring out the math but implementation didnt require many decisions other than what helpers to make 

- initialisation - currently after google search determined it was best to randomly initialise the weights (with statitical average or center around 0 so its balanced - it helps improve learning so all the nodes dont just learn exactly the same way)

- should I store data for training seperately - eventually decided that it was easier to just store the outputs inside the node
    - so the outputs and raw outputs are stored on the network after a forward pass - it is not checked but after a forward pass the data is available for a backpropogation step 
    - behaviour is undefined if you do a backpropogation step without a forward pass
        - you must do a forward pass, and then compare the prediciton to the correct answer - use this to do the backpropogation step

- decided NOT to use matrixes as the goal of the project was just to learn how neural networks work

- dataset - used the classic dataset - was the appropriate input size as well

- training - set the training coefficient to 0.01 as 0.1 caused the network to break and fly to infinity - eventuallky became NAN

- Saving - ideally wanted to avoid it but the training is fairly slow. 
    - decided to store at appdata (this code was broguht from another progaram) however this is maybe a mistake for sharing the neural network
    - decided not to store more than weights/biases - this means the outputs are not stored and any data from a forward pass will be lost (so prediction should be used for training)
    - decided to simply loop through all the weights and write the binary to the file, then loop through all the biases and write them in the same way
        - then do the exact reverse to create a neural network
        - this means reading is dependent on the neural network shape being the same - undefined behaviour if the network shape is changed

- Canvas preprocessing - ended up being necessary as the neural network was only trained on a specific formats 
- decided to do something a bit simple - jsut wanted to see it work - draw using left click, some keybinds for some functions (no buttons) and press space will format the data (visible on screen) by antialiassing and shifting center to the middle and forward pass it through the network - printing the output and top prediction

##### Resources used for research

29-7-26
https://medium.com/@robin5002234/handwritten-digit-recognition-with-neural-networks-from-theory-to-implementation-bb12b9bf13e3
(this implementation uses a python library though, only the structure of the neural network was inspired)

29-7-26
Backpropagation, intuitively | Deep Learning Chapter 3 (3Blue1Brown)
https://www.youtube.com/watch?v=Ilg3gGewQ5U&t=24s

29-7-26
Backpropagation calculus | Deep Learning Chapter 4 (3Blue1Brown)
https://www.youtube.com/watch?v=tIeHLnjs5U8

29-7-26
https://en.wikipedia.org/wiki/Softmax_function

Dataset used 
30-7-26
https://www.kaggle.com/datasets/oddrationale/mnist-in-csv

site etc

AI model used for explaining and researching
google/gemini-flash-3.6 29/7/26

##### Setup and dependencies
See SETUP.md for running the project and any project dependencies

