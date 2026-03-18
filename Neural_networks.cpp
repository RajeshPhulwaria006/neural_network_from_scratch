#include <iostream>
#include <vector>
#include <cmath>
#include <cstdlib>
#include <ctime>

using namespace std;

// Activation Functions
double sigmoid(double x)
{
    return 1.0 / (1.0 + exp(-x));
}

double d_sigmoid_from_output(double y)
{
    return y * (1.0 - y);
}

double tanh_act(double x)
{
    return tanh(x);
}

double d_tanh_from_output(double y)
{
    return 1.0 - y * y;
}

// ---------- Neural Network ----------
class NeuralNetwork
{
public:
    // weights
    vector<vector<double>> W1; // 2 → 2
    vector<vector<double>> W2; // 2 → 1

    // biases
    vector<double> b1;
    vector<double> b2;

    NeuralNetwork()
    {
        srand(time(nullptr));

        W1 = vector<vector<double>>(2, vector<double>(2));
        W2 = vector<vector<double>>(2, vector<double>(1));

        b1 = vector<double>(2);
        b2 = vector<double>(1);

        initWeights();
    }

    void initWeights()
    {
        for (auto &row : W1)
            for (double &w : row)
                w = ((double)rand() / RAND_MAX) * 2 - 1;

        for (auto &row : W2)
            for (double &w : row)
                w = ((double)rand() / RAND_MAX) * 2 - 1;
    }

    double forward(vector<double> &x, vector<double> &z1, vector<double> &a1)
    {

        z1.resize(2);
        a1.resize(2);

        // Hidden layer
        for (int j = 0; j < 2; j++)
        {
            z1[j] = b1[j];
            for (int i = 0; i < 2; i++)
                z1[j] += x[i] * W1[i][j];

            a1[j] = tanh_act(z1[j]);
        }

        // Output layer
        double z2 = b2[0];
        for (int j = 0; j < 2; j++)
            z2 += a1[j] * W2[j][0];

        return sigmoid(z2);
    }

    void train(vector<vector<double>> &X, vector<vector<double>> &Y, double lr, int epochs)
    {
        for (int e = 0; e < epochs; e++)
        {
            double loss = 0;

            for (int n = 0; n < 4; n++)
            {
                vector<double> z1, a1;
                double y_hat = forward(X[n], z1, a1);

                double error = y_hat - Y[n][0];
                loss += error * error;

                // Output gradient
                double d_out = error * d_sigmoid_from_output(y_hat);

                // Hidden gradients
                vector<double> d_hidden(2);
                for (int j = 0; j < 2; j++)
                    d_hidden[j] = d_out * W2[j][0] * d_tanh_from_output(a1[j]);

                // Update W2 & b2
                for (int j = 0; j < 2; j++)
                    W2[j][0] -= lr * d_out * a1[j];
                b2[0] -= lr * d_out;

                // Update W1 & b1
                for (int i = 0; i < 2; i++)
                    for (int j = 0; j < 2; j++)
                        W1[i][j] -= lr * d_hidden[j] * X[n][i];

                for (int j = 0; j < 2; j++)
                    b1[j] -= lr * d_hidden[j];
            }

            if (e % 1000 == 0)
                cout << "Epoch " << e << " | Loss: " << loss / 4 << endl;
        }
    }

    double predict(vector<double> x)
    {
        vector<double> z1, a1;
        return forward(x, z1, a1);
    }
};

// ---------- MAIN ----------
int main()
{
    NeuralNetwork nn;

    vector<vector<double>> X = {
        {0, 0},
        {0, 1},
        {1, 0},
        {1, 1}
    };

    vector<vector<double>> Y = {
        {0},
        {1},
        {1},
        {0}
    };

    cout << "Training XOR..." << endl;
    nn.train(X, Y, 0.1, 10000);

    cout << "\nPredictions:\n";
    for (auto &x : X)
    {
        cout << x[0] << " XOR " << x[1]
             << " = " << nn.predict(x) << endl;
    }

    return 0;
}
