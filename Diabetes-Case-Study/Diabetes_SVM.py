#############################################################################
#   Required python packages
#############################################################################
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler

#############################################################################
#   FunctionName : read_data
#   Description : Read data into dataframe
#############################################################################

def main():
    df = pd.read_csv("diabetes.csv")

    print(df.head)

    X = df.drop(columns=['Outcome'])
    Y = df['Outcome']

    print(X.shape)
    print(Y.shape)

    scaler = StandardScaler()
    X_scaler = scaler.fit_transform(X)

    X_train, X_test, Y_train, Y_test = train_test_split(X_scaler, Y , test_size=0.2, random_state=42)

    print(X_train[:5])  # Shows first 5 rows directly

    model = SVC(kernel='linear', C=1)

    model.fit(X_train, Y_train)

    joblib.dump(model, "diabetes_svm.joblib")

    Y_pred = model.predict(X_test)

    print("Accuracy score is : ", accuracy_score(Y_test, Y_pred) * 100)


if __name__ == "__main__":
    main()