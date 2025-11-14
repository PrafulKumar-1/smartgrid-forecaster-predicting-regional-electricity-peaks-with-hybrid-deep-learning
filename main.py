import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, GRU, Conv1D, MaxPooling1D, Flatten, TimeDistributed, RepeatVector
from tensorflow.keras.optimizers import Adam
from datetime import datetime, timedelta
import matplotlib.pyplot as plt

# Generate synthetic data
def generate_synthetic_data(n_samples=1000):
    dates = [datetime(2023, 1, 1) + timedelta(days=i) for i in range(n_samples)]
    dates_str = [d.strftime('%Y-%m-%d') for d in dates]
    temperature = np.random.uniform(0, 30, n_samples)
    economic_index = np.random.uniform(80, 120, n_samples)
    # Electricity demand is influenced by temperature, economic index, and a seasonal component
    electricity_demand = 100 + 2 * temperature + 0.5 * economic_index + 20 * np.sin(np.linspace(0, 10 * np.pi, n_samples)) + np.random.normal(0, 5, n_samples)
    data = {'date': dates_str, 'temperature': temperature, 'economic_index': economic_index, 'electricity_demand': electricity_demand}
    df = pd.DataFrame(data)
    df['date'] = pd.to_datetime(df['date'])
    df = df.set_index('date')
    return df

# Data preprocessing
def preprocess_data(df, sequence_length=30):
    scaler = MinMaxScaler()
    df['temperature'] = scaler.fit_transform(df[['temperature']])
    df['economic_index'] = scaler.fit_transform(df[['economic_index']])
    df['electricity_demand'] = scaler.fit_transform(df[['electricity_demand']])

    X, y = [], []
    for i in range(len(df) - sequence_length):
        X.append(df[['temperature', 'economic_index', 'electricity_demand']].iloc[i:i+sequence_length].values)
        y.append(df['electricity_demand'].iloc[i+sequence_length])

    X = np.array(X)
    y = np.array(y)
    return X, y, scaler

# Hybrid Deep Learning Model (LSTM-CNN)
def create_hybrid_model(sequence_length, n_features):
    model = Sequential()
    model.add(TimeDistributed(Conv1D(filters=64, kernel_size=3, activation='relu'), input_shape=(sequence_length, n_features, 1)))
    model.add(TimeDistributed(MaxPooling1D(pool_size=2)))
    model.add(TimeDistributed(Flatten()))
    model.add(LSTM(50, activation='relu'))
    model.add(Dense(1))
    model.compile(optimizer='adam', loss='mse')
    return model

# Train the model
def train_model(model, X_train, y_train, X_val, y_val, epochs=10, batch_size=32):
    history = model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, validation_data=(X_val, y_val), verbose=0)
    return history

# Evaluate the model
def evaluate_model(model, X_test, y_test):
    loss = model.evaluate(X_test, y_test, verbose=0)
    return loss

# Make predictions
def make_predictions(model, X, scaler):
    predictions = model.predict(X)
    # Reshape predictions to 2D array before inverse transform
    predictions = predictions.reshape(-1, 1)
    predictions = scaler.inverse_transform(predictions)
    return predictions

# Main function
def main():
    # Generate synthetic data
    df = generate_synthetic_data()

    # Preprocess data
    sequence_length = 60
    X, y, scaler = preprocess_data(df, sequence_length)

    # Split data into training, validation, and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.25, random_state=42) # 0.25 x 0.8 = 0.2

    # Reshape X_train, X_val, X_test for CNN input
    n_features = X_train.shape[2]
    X_train = X_train.reshape((X_train.shape[0], sequence_length, n_features, 1))
    X_val = X_val.reshape((X_val.shape[0], sequence_length, n_features, 1))
    X_test = X_test.reshape((X_test.shape[0], sequence_length, n_features, 1))

    # Create and train the hybrid model
    model = create_hybrid_model(sequence_length, n_features)
    history = train_model(model, X_train, y_train, X_val, y_val)

    # Evaluate the model
    loss = evaluate_model(model, X_test, y_test)
    print(f'Test Loss: {loss}')

    # Make predictions on the test set
    predictions = make_predictions(model, X_test, scaler)

    # Inverse transform the actual values for comparison
    y_test_original_scale = scaler.inverse_transform(y_test.reshape(-1, 1))

    # Plot the results
    plt.figure(figsize=(12, 6))
    plt.plot(y_test_original_scale, label='Actual Demand')
    plt.plot(predictions, label='Predicted Demand')
    plt.xlabel('Time')
    plt.ylabel('Electricity Demand')
    plt.title('Electricity Demand Forecasting')
    plt.legend()
    plt.show()

if __name__ == "__main__":
    main()