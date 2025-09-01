import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import precision_score, recall_score, ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

def main():

    st.title('Clasificacion binaria - Web App')
    st.sidebar.title('Clasificacion binaria')

    st.markdown('¿Són los hongos comestibles o venenosos?')
    st.sidebar.markdown('Menu para clasificacion binaria')

    @st.cache_data(persist=True)
    def load_data():
        data = pd.read_csv('./data/mushrooms.csv')
        label = LabelEncoder()
        for col in data.columns:
            data[col] = label.fit_transform(data[col])
        return data
    
    @st.cache_data(persist=True)
    def split(data):
        y = data['class']
        X = data.drop(columns=['class'])
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=0)
        return X_train, X_test, y_train, y_test
    
    def plot_metrics(metrics_list):
        if 'Matriz de confusion' in metrics_list:
            st.subheader('Matriz de confusion')
            fig, ax = plt.subplots(figsize=(8,6))
            ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, display_labels=class_names, ax=ax)
            st.pyplot(fig)
            plt.close()
        if 'Curva Roc' in metrics_list:
            st.subheader('Curva ROC')
            fig, ax = plt.subplots(figsize=(8,6))
            RocCurveDisplay.from_estimator(model, X_test, y_test,ax=ax)
            st.pyplot(fig)
            plt.close()
        if 'Curva Precision-Recall' in metrics_list:
            st.subheader('Curva Precision-Recall')
            fig, ax = plt.subplots(figsize=(8,6))
            PrecisionRecallDisplay.from_estimator(model, X_test, y_test,ax=ax)
            st.pyplot(fig)
            plt.close()

    df = load_data()
    X_train, X_test, y_train, y_test = split(df)
    class_names = ['comestible', 'venenoso']

    st.sidebar.subheader('Elegir modelo')
    classifier = st.sidebar.selectbox('Clasificador', ('Support Vector Machine', 'Random Forest', 'Logistic Regression'))

    if classifier == 'Support Vector Machine':
        st.sidebar.subheader('Parámetros del modelo')
        C = st.sidebar.number_input('C (Regularización)', 0.01, 10.0, step=0.01, key='C')
        kernel = st.sidebar.radio('Kernel', ('rbf', 'linear'), key='kernel')
        gamma = st.sidebar.radio('Gamma (Kernel Coeficiente)', ('scale', 'auto'), key='gamma')

        metrics = st.sidebar.multiselect('Métricas de evaluación', ('Matriz de confusion', 'Curva Roc', 'Curva Precision-Recall'))

        if st.sidebar.button('Clasificar', key='classify'):
            st.subheader('Support Vector Machine')
            model = SVC(C=C, kernel=kernel, gamma=gamma)
            model.fit(X_train, y_train)
            accuracy = model.score(X_test, y_test)
            y_pred = model.predict(X_test)
            st.write(f'Accuracy: {accuracy}')
            st.write(f'Precision: {precision_score(y_test, y_pred)}')
            st.write(f'Recall: {recall_score(y_test, y_pred)}')
            plot_metrics(metrics)


    if classifier == 'Logistic Regression':
        st.sidebar.subheader('Parámetros del modelo')
        C = st.sidebar.number_input('C (Regularización)', 0.01, 10.0, step=0.01, key='C')
        max_iter = st.sidebar.slider('Max Iteraciones', 100, 500, key='max_iter')

        metrics = st.sidebar.multiselect('Métricas de evaluación', ('Matriz de confusion', 'Curva Roc', 'Curva Precision-Recall'))

        if st.sidebar.button('Clasificar', key='classify'):
            st.subheader('Regresion Logistca')
            model = LogisticRegression(C=C, max_iter=max_iter)
            model.fit(X_train, y_train)
            accuracy = model.score(X_test, y_test)
            y_pred = model.predict(X_test)
            st.write(f'Accuracy: {accuracy}')
            st.write(f'Precision: {precision_score(y_test, y_pred)}')
            st.write(f'Recall: {recall_score(y_test, y_pred)}')
            plot_metrics(metrics)

    if classifier == 'Random Forest':
        st.sidebar.subheader('Parámetros del modelo')
        n_estimators = st.sidebar.number_input('Número de árboles', 100, 5000, step=10, key='n_estimators')
        max_depth = st.sidebar.number_input('Profundidad máxima', 1, 20, step=1, key='max_depth')
        bootstrap = st.sidebar.radio('Bootstrap samples cuando se construyen árboles', (True, False), key='bootstrap')

        metrics = st.sidebar.multiselect('Métricas de evaluación', ('Matriz de confusion', 'Curva Roc', 'Curva Precision-Recall'))

        if st.sidebar.button('Clasificar', key='classify'):
            st.subheader('Bosque Aleatorio')
            model = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth, bootstrap=bootstrap, n_jobs=-1)
            model.fit(X_train, y_train)
            accuracy = model.score(X_test, y_test)
            y_pred = model.predict(X_test)
            st.write(f'Accuracy: {accuracy}')
            st.write(f'Precision: {precision_score(y_test, y_pred)}')
            st.write(f'Recall: {recall_score(y_test, y_pred)}')
            plot_metrics(metrics)


    if st.sidebar.checkbox('Mostrar datos crudos'):
        st.subheader('Datos crudos')
        st.write(df)

if __name__ == '__main__':
    main()