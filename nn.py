#nn.py

import numpy as np
import math

class NN_Layer:
    def __init__(self, n_inputs, n_neurons):
        self.weights = 0.10 * np.random.randn(n_inputs, n_neurons)
        self.biases = np.zeros((1, n_neurons))
    def forward(self, inputs):
        self.output = np.dot(inputs, self.weights) + self.biases
        return self.output

class Activation:
    def relu(self, inputs):
        self.output = np.maximum(0, inputs)
        return self.output


class MyNN():
    def __init__(self, n_inputs, n_outputs, n_neurons, n_hidden):
        self.input_Layer =NN_Layer(n_inputs, n_neurons)
        self.hidden_Layers = []
        for i in range(n_hidden):
            self.hidden_Layers.append(NN_Layer(n_neurons, n_neurons))
        self.output_Layer= NN_Layer(n_neurons, n_outputs)
        self.act = Activation()

    def forward(self, x):
        x = self.act.relu(self.input_Layer.forward(x))
        for layer in self.hidden_Layers:
            x = self.act.relu(layer.forward(x))
        x = self.output_Layer.forward(x)
        return x

print(math.e)

########################################################################################
                 #Test
########################################################################################

X = [[1, 2, 3, 2.5],
     [2.0, 5.0, -1.0, 2.0],
     [-1.5, 2.7, 3.3, -0.8]]

net = MyNN(4,5,5,2)
output = net.forward(X)
print(output)


