
from config import config
import pandas as pd

import sys
from pathlib import Path


train_df = pd.read_csv(config.paths.path_to_train_csv)
test_df = pd.read_csv(config.paths.path_to_test_csv)




# строим словарь один раз, до вызова preprocess, используя сырой train_df с Survived



def preprocess(df):
    df = df.copy()
    passenger_ids = df['PassengerId'].copy()

    df['Embarked'] = df['Embarked'].fillna('S')
    # Обрабатываем пропуск в Fare (актуально для test.csv)
    df['Fare'] = df['Fare'].fillna(df['Fare'].median())

    df['Initial'] = df.Name.str.extract('([A-Za-z]+)\.')
    df['Initial'] = df['Initial'].replace(
        ['Mlle','Mme','Ms','Dr','Major','Lady','Countess','Jonkheer','Col','Rev','Capt','Sir','Don'],
        ['Miss','Miss','Miss','Mr','Mr','Mrs','Mrs','Other','Other','Other','Mr','Mr','Mr']
    )

    df.loc[(df.Age.isnull())&(df.Initial=='Mr'),'Age']=33
    df.loc[(df.Age.isnull())&(df.Initial=='Mrs'),'Age']=36
    df.loc[(df.Age.isnull())&(df.Initial=='Master'),'Age']=5
    df.loc[(df.Age.isnull())&(df.Initial=='Miss'),'Age']=22
    df.loc[(df.Age.isnull())&(df.Initial=='Other'),'Age']=46

    df['Age_band']=0
    df.loc[df['Age']<=16,'Age_band']=0
    df.loc[(df['Age']>16)&(df['Age']<=32),'Age_band']=1
    df.loc[(df['Age']>32)&(df['Age']<=48),'Age_band']=2
    df.loc[(df['Age']>48)&(df['Age']<=64),'Age_band']=3
    df.loc[df['Age']>64,'Age_band']=4

    df['Family_Size'] = df['Parch'] + df['SibSp']
    df['Alone'] = 0
    df.loc[df.Family_Size==0,'Alone']=1

    df['Fare_cat']=0
    df.loc[df['Fare']<=7.91,'Fare_cat']=0
    df.loc[(df['Fare']>7.91)&(df['Fare']<=14.454),'Fare_cat']=1
    df.loc[(df['Fare']>14.454)&(df['Fare']<=31),'Fare_cat']=2
    df.loc[(df['Fare']>31)&(df['Fare']<=513),'Fare_cat']=3

    known_titles = ['Mr', 'Mrs', 'Miss', 'Master']
    df['Initial'] = df['Initial'].apply(lambda x: x if x in known_titles else 'Other')

    # ИСПРАВЛЕНИЕ: Создаем Is_Woman_Or_Child ДО того, как перевели Sex и Initial в числа
    df['Is_Woman_Or_Child'] = ((df['Age'] < 12) | (df['Initial'] == 'Master') | (df['Sex'] == 'female')).astype(int)

    # Теперь переводим в числа
    df['Initial'] = df['Initial'].replace(['Mr','Mrs','Miss','Master','Other'],[0,1,2,3,4]).astype(float)
    df['Sex'] = df['Sex'].replace(['male','female'],[0,1]).astype(int)
    df['Embarked'] = df['Embarked'].replace(['S','C','Q'],[0,1,2]).astype(int)

    # Name и Ticket нужны были только для построения Family_Group — теперь дропаем
    cols_to_drop = ['Name','Age','Ticket','Fare','Cabin','PassengerId']
    if 'Survived' in df.columns:
        cols_to_drop.append('Survived')

    df = df.drop(cols_to_drop, axis=1)

    return df, passenger_ids




# get_data
def get_train_data():
    X, passenger_ids = preprocess(train_df)
    y = train_df['Survived']
    return X, y


def get_test_data():
    X_test, passenger_ids = preprocess(test_df)
    return X_test, passenger_ids