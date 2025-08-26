import streamlit as st
import joblib
import pandas, numpy

model = joblib.load("logistic_model.pkl")
features = joblib.load("model_features.pkl")

st.title('Titanic: Survived or Not')
st.header("Logistic Regression")

with st.form("Passenger_Details"):
    pClass = st.number_input("Passenger Class ")
    age = float(st.number_input("enter the age "))
    sibs = st.number_input("no. of siblings")
    isMale = st.checkbox("Is male?")
    parch = st.number_input("enter the parch")
    fare = float(st.number_input("enter the fare"))
    embQ = st.checkbox("embarked: Q")
    embS = st.checkbox("embarked: S")
    submit     = st.form_submit_button("Predict")

if submit:

    ls = numpy.array([[pClass, age, sibs, isMale, parch, fare, embQ, embS]])
    df = pandas.DataFrame(ls, columns=features)   
    result = model.predict(df)

    print(result)
    if result[0] == 0:
        st.write("Too bad the passenger is dead")
    else:
        st.write("Looks like the passenger survived")