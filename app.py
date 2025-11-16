import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import joblib


st.title("Анализ учебного расписания")

# ==============================
# 1️⃣ Загрузка модели и preprocessor
# ==============================
# Убедитесь, что в Colab вы сохранили их:
# joblib.dump(model, "model.pkl")
# joblib.dump(preprocessor, "preprocessor.pkl")
model = joblib.load("model.pkl")
preprocessor = joblib.load("preprocessor.pkl")

# ==============================
# 2️⃣ Загрузка CSV с расписанием
# ==============================
uploaded_file = st.file_uploader("Загрузите CSV с расписанием", type="csv")

if uploaded_file:
    schedule = pd.read_csv(uploaded_file)

    # Предсказание длительности занятий
    X_schedule = schedule.drop("duration", axis=1, errors="ignore")
    X_prep = preprocessor.transform(X_schedule)
    schedule["predicted_duration"] = model.predict(X_prep)

    st.subheader("Расписание с предсказанными длительностями")
    st.dataframe(schedule)

    # ==============================
    # 3️⃣ Визуализация длительности по типу занятий
    # ==============================
    st.subheader("Длительность занятий по типу")
    plt.figure(figsize=(8,6))
    sns.boxplot(x="type", y="predicted_duration", data=schedule)
    plt.xlabel("Тип занятия")
    plt.ylabel("Предсказанная длительность (мин)")
    st.pyplot(plt.gcf())
    plt.clf()

    # ==============================
    # 4️⃣ Загрузка преподавателей
    # ==============================
    st.subheader("Загрузка преподавателей (суммарная длительность занятий)")
    teacher_load = schedule.groupby("teacher")["predicted_duration"].sum().reset_index()
    st.bar_chart(teacher_load.set_index("teacher"))

    # ==============================
    # 5️⃣ Проверка конфликтов по преподавателям
    # ==============================
    conflicts = schedule.groupby(["teacher","day","slot"]).size()
    conflicts = conflicts[conflicts > 1]
    if not conflicts.empty:
        st.warning("Обнаружены конфликты по преподавателям!")
        st.dataframe(conflicts)
    else:
        st.success("Конфликтов по преподавателям не обнаружено")
