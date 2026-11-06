# IMPORTATION BIBLIOTTHIQUES
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import MinMaxScaler
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
from sklearn.model_selection import train_test_split


# ------ PARTIE 1 : INTRODUCTION AU DATASET------

# Chargement Dataset
df = pd.read_csv('titanic.csv')

# 1 - ANALYSE LE DATASET

# Types de donnees
print('\n===== Types de donnees =====')
print(df.dtypes)
numeriques = df.select_dtypes(include="number").columns.tolist()
categorie = df.select_dtypes(exclude="number").columns.tolist()
print('Types numeriques : ',numeriques)
print('Types categories : ',categorie)

# afficher les premieres lignes du datasaet
print('\n===== les premieres lignes =====')
print(df.head())

# Afficher les valeurs manquantes
print('\n===== verifier les valeurs manquantes =====')
print(df.isnull().sum())


# ------ PARTIE 2 : NETTOYAGE DES DONNEES ------

# Apres commence le nettoyage on va faire separation entre Entrainemet et Test
X = df.drop(columns="Survived")
y = df["Survived"]
X_train, X_test, y_train, y_test = train_test_split(
    X,y, test_size=0.2, random_state=42, stratify=y
)
X_train, X_test = X_train.copy(), X_test.copy()
print("Train : ",X_train.shape, "| Test : ", X_test.shape)

# 1 - GESTION DES VALEURS MANQUANTES

# Les colonnes avec des valeurs manquantes
print(X_train.isnull().sum()[df.isnull().sum() > 0])

# Verifier les valeur manquantes qui depassant 40%
num_manquant = (X_train.isnull().sum() / len(df)) * 100
#print(num_manquant.round(2))

# Affichage les colonnes qui depasse 40% de valeurs manquantes
colonne_supp = num_manquant[num_manquant>40].index.tolist()

# Apres identification les colonne maintenant on va supprime la colonne
X_train = X_train.drop(columns=colonne_supp)
X_test = X_test.drop(columns=colonne_supp)

# Calculer et Remplacer la mediane pour les variables numeriques 

# Calculer
mediane_num = X_train['Age'].median()
print(mediane_num)
mediane_num1 = X_train['Fare'].median()
print(mediane_num1)

# Remplacer les valeurs manquantes
X_train['Age'] = X_train['Age'].fillna(mediane_num)
X_train['Fare'] = X_train['Fare'].fillna(mediane_num1)

# apres remplacement les valeurs manquantes
print("\n ===== apres remplacement les valeurs manquantes =====")
print(X_train.isnull().sum())

# Calculer et Remplacer le mode pour les variables categorielles

mode_cat = X_train['Embarked'].mode()[0]
print(mode_cat)


# Remplacer les valeurs manquantes
X_train['Embarked'] = X_train['Embarked'].fillna(mode_cat)

# Apres remplacement les valeurs manquantes
print("\n ===== apres remplacement les valeurs manquantes =====")
print(X_train.isnull().sum())

# 2 -GESTION DES VALEURS ABERRANTES

# Utilisation boxplots pour détecter des valeurs aberrantes dans les variables numériques.
var_numerique = ['Age', 'SibSp', 'Parch', 'Fare']

fig, axes = plt.subplots(1, 4, figsize=(14, 4))
for ax, col in zip(axes, var_numerique):
    sns.boxplot(y=X_train[col], ax=ax)
    ax.set_title(col)
plt.suptitle('Boxplot avant traitement des aberrantes')
plt.tight_layout()
plt.show()

#remplassage ou supression les valeurs aberrantes avec la matehode IQR


#pour calculer Q1 et Q3
Q1 = X_train['Age'].quantile(0.25)
Q3 = X_train['Age'].quantile(0.75)

#calculer IQR
IQR = Q3-Q1

#definiton les bornes
L = Q1 - 1.5 * IQR
U = Q3 + 1.5 * IQR

#ce code pour remplacer les valeurs aberrantes par la médiane
X_train.loc[(X_train['Age'] >= L) & (X_train['Age'] <= U ),'Age'] = mediane_num

# ------ PARTIE 3 : TRANSFORMATION DES DONNEES ------

# 1 - ENCODAGE DES VARIABLES CATEGORIELLES

# Identification des colonnes catégorielles
colonne_categorie = df.select_dtypes(exclude="number").columns.tolist()
print('Colonnes categorielles : ',colonne_categorie)

#selectionner les colonnes 
categorielle_col = ['Sex', 'Embarked']
#initialisation de l'encodeur
encoder = OneHotEncoder()

#encodage des donnees 
encoded_train = encoder.fit_transform(X_train[categorielle_col]).toarray()
encoded_test = encoder.fit_transform(X_test[categorielle_col]).toarray()

print('categorie : ', encoder.categories_)
print('Noms des colonnes : ',encoder.get_feature_names_out())
print('Resultat One-Hot Encoding : ')
print(encoded_train)
print("\n")
print(encoded_test)

# 2 - NORMALISATION ET STANDARDISATION

#Normalisation
print('\n===== Normalisation =====')

MinMax = MinMaxScaler().fit(X_train[var_numerique])

X_train_MinMax, X_test_MinMax = X_train.copy(), X_test.copy()
X_train_MinMax[var_numerique] = MinMax.transform(X_train[var_numerique])
X_test_MinMax[var_numerique] = MinMax.transform(X_test[var_numerique])

print("\nResultat apres normalisées :")
print(X_train_MinMax.head())

#Standardisation
print('\n===== Standardisation =====')
Std = StandardScaler().fit(X_train[var_numerique])

X_train_Std, X_test_Std = X_train.copy(), X_test.copy()
X_train_Std[var_numerique] = Std.transform(X_train[var_numerique])
X_test_Std[var_numerique] = Std.transform(X_test[var_numerique])

print("\nResultat apres standardisation :")
print(X_train_Std.head())

#Histogrammes
# Histogrammes
for col in ['Age','Fare']:
  fig, axes = plt.subplots(1, 3, figsize=(14, 3.5))
  axes[0].hist(X_train[col], bins=25); axes[0].set_title(f"{col} - original")
  axes[1].hist(X_train_MinMax[col], bins=25); axes[1].set_title(f"{col} - MinMax")
  axes[2].hist(X_train_Std[col], bins=25); axes[2].set_title(f"{col} - Z-score")
  plt.tight_layout()
  plt.show()

# ------ PARTIE 4 : GESTION DES DONNEES DESEQUILIBRE ------
# 1 - IDENTIFICATION DU DEDEQUILIBRES DES CLASSES

print(y_train.value_counts())

# 2 - GESTION DU DESEQUILIBRE

#Sous-echantillonnage (Undersampling)
X_train_under, y_train_under = RandomUnderSampler(random_state=42).fit_resample(X_train_Std, y_train)
print("Sous-echantillonnage", y_train_under.value_counts())

#Sur-echantillonnage avec SMOTE
X_train_num = X_train_Std[var_numerique]
X_train_smote, y_train_smote = SMOTE(random_state=42).fit_resample(X_train_num, y_train)

print("Sous-echantillonnage", y_train_smote.value_counts())

# =================== FIN =======================