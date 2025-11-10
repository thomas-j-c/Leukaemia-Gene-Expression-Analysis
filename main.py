import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split, RepeatedStratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from tensorflow import keras

def kerasNN(dataFrame: pd.DataFrame):
    dataFrame.dropna(inplace=True)
    Y = pd.get_dummies(dataFrame["type"])
    X = dataFrame.drop(["samples", "type"], axis=1)
    x_train, x_test, y_train, y_test = train_test_split(X, Y, train_size=0.4, stratify=Y)

    inputs = keras.Input(shape=(x_train.shape[1],))
    hidden = keras.layers.Dense(30, activation="relu")(inputs)
    hidden_1 = keras.layers.Dense(40, activation="relu")(hidden)
    hidden_2 = keras.layers.Dense(30, activation="relu")(hidden_1)
    output = keras.layers.Dense(5, activation="softmax")(hidden_2)

    model = keras.Model(inputs=inputs, outputs=output)
    optimiser = keras.optimizers.Adam(learning_rate=0.005)

    model.compile(optimizer=optimiser,
                  loss=keras.losses.CategoricalCrossentropy(),
                  metrics=[keras.metrics.CategoricalAccuracy()])
    history = model.fit(x_train, y_train, epochs=3000, validation_split=0.5)

    plt.plot(history.epoch, history.history["val_loss"], label="Validation Loss")

    plt.plot(history.epoch, history.history["val_categorical_accuracy"], label="Validation Accuracy")

    plt.xlabel("Epoch")
    plt.title("Validation Loss and Accuracy over Training Epochs")

    plt.legend()
    plt.savefig("Loss_Acc_Adam_3k_eps_20_40_20.png")

    stratified = RepeatedStratifiedKFold(n_splits=5, n_repeats=10)

    score = 0
    Y_converted = Y.idxmax(axis="columns")

    for train_index, test_index in stratified.split(X, Y_converted):
        x_train, x_test = X.iloc[train_index], X.iloc[test_index]
        y_train, y_test = Y_converted.iloc[train_index], Y_converted.iloc[test_index]

        predictions = pd.DataFrame(model.predict(x_test), columns=Y.columns).idxmax(axis="columns")

        score += accuracy_score(y_test, predictions, normalize=True)
        print(confusion_matrix(y_test, predictions))

    print(score / 50)
    
def RandomForest(dataFrame: pd.DataFrame):
    Y = dataFrame["type"]
    X = dataFrame.drop(["samples", "type"], axis=1)

    x_train, _, y_train, _ = train_test_split(X, Y, train_size=0.4, stratify=Y)

    rfc = RandomForestClassifier(n_estimators=300)
    rfc.fit(x_train, y_train)

    stratified = RepeatedStratifiedKFold(n_splits=5, n_repeats=10)

    score = 0
    confusionMatrices = []

    for train_index, test_index in stratified.split(X, Y):
        x_train, x_test = X.iloc[train_index], X.iloc[test_index]
        y_train, y_test = Y.iloc[train_index], Y.iloc[test_index]

        predictions = rfc.predict(x_test)
        confusionMatrices.append(confusion_matrix(y_test, predictions))
        score += accuracy_score(y_test, predictions, normalize=True)

    print(score / 50)

if __name__ == '__main__':
    data = pd.read_csv("../data/Leukaemia Data.csv")
    RandomForest(data)
