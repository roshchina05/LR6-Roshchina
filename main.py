# Блок 1. Подключение библиотек
# Импорт библиотек для генерации данных, кластеризации, анализа и визуализации.
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
import pandas as pd
from sklearn.cluster import KMeans
from collections import Counter
import seaborn as sb

# Блок 2. Демонстрационный код построения графика 
# fig, ax = plt.subplots()
# ax.plot([1, 2, 3, 4], [1, 4, 2, 5])
# plt.ylabel('some numbers')
# plt.show()

# Блок 3. Генерация исходного набора данных
# make_blobs формирует синтетический набор данных из 200 объектов,
# 4 кластера, стандартное отклонение 0.5, random_state для воспроизводимости.
dataset, classes = make_blobs(
    n_samples=200, n_features=2, centers=4, cluster_std=0.5, random_state=0
)

# Блок 4. Преобразование данных в DataFrame
# Создание таблицы DataFrame с именованными столбцами var1 и var2.
df = pd.DataFrame(dataset, columns=["var1", "var2"])
print(df.head(2))

# Блок 5. Определение оптимального числа кластеров методом локтя
from yellowbrick.cluster import KElbowVisualizer
model = KMeans()
visualizer = KElbowVisualizer(model, k=(1, 12), force_model=True).fit(df)
visualizer.show(outpath="elbow.png")

# Блок 6. Обучение итоговой модели KMeans
# n_clusters=4 — число кластеров, init='k-means++' — улучшенная инициализация.
kmeans = KMeans(n_clusters=4, init="k-means++", random_state=0).fit(df)

# Блок 7. Вывод результатов кластеризации в консоль
# labels_ — метки кластеров, cluster_centers_ — координаты центроидов,
# inertia_ — внутрикластерная сумма квадратов, n_iter_ — число итераций.
print(kmeans.labels_)
print(kmeans.cluster_centers_)
print(kmeans.inertia_)
print(kmeans.n_iter_)

# Блок 8. Подсчёт количества объектов в каждом кластере
# Counter подсчитывает число объектов каждого кластера.
print(Counter(kmeans.labels_))


# Блок 9. Построение диаграммы рассеяния
plt.figure(figsize=(10, 6))
sb.scatterplot(data=df, x="var1", y="var2", hue=kmeans.labels_)

# Блок 10. Нанесение центроидов и сохранение графика
plt.scatter(
    kmeans.cluster_centers_[:, 0],
    kmeans.cluster_centers_[:, 1],
    marker="X",
    c="r",
    s=80,
    label="centroids",
)
plt.legend()
plt.savefig("clusters.png")
plt.close()