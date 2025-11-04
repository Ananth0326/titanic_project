import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings("ignore")  # Remove FutureWarning & SettingWithCopyWarning

# ---------- Load & Clean Data ----------
def load_data():
    df = pd.read_csv("train.csv")
    
    # Fill missing values safely
    df['Age'] = df['Age'].fillna(df['Age'].median())
    df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])
    df['Fare'] = df['Fare'].fillna(df['Fare'].median())

    # Encode categorical variables
    df['Sex'] = LabelEncoder().fit_transform(df['Sex'])
    df['Embarked'] = LabelEncoder().fit_transform(df['Embarked'])

    features = ['Pclass','Sex','Age','SibSp','Parch','Fare','Embarked']
    X = df[features]
    y = df['Survived']
    return df, X, y

# ---------- Train Models ----------
def train_models(X, y):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    # Logistic Regression
    lr = LogisticRegression(max_iter=500)
    lr.fit(X_train, y_train)
    lr_acc = accuracy_score(y_test, lr.predict(X_test))
    # Random Forest
    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    rf.fit(X_train, y_train)
    rf_acc = accuracy_score(y_test, rf.predict(X_test))
    return lr, rf, lr_acc, rf_acc

# ---------- Utility: ASCII bar ----------
def make_bar(pct):
    return "█" * int(pct/5)

# ---------- Phase 1: Survival Plots ----------
def plot_phase1_counts(labels, survived_counts, nonsurvived_counts, title):
    plt.figure(figsize=(6,5))
    x = np.arange(len(labels))
    plt.bar(x-0.2, survived_counts, width=0.4, label='Survived', color='green')
    plt.bar(x+0.2, nonsurvived_counts, width=0.4, label='Non-Survived', color='red')
    plt.xticks(x, labels, rotation=45)
    plt.ylabel("Count")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()

def phase1(df, lr, acc):
    while True:
        print("\n--- Phase 1: Normal Survival Analysis ---")
        print(f"Logistic Regression Accuracy: {acc*100:.2f}%")
        print("\nChoose an option:")
        print("1. Survival by Class")
        print("2. Survival by Sex & Age")
        print("3. Survival by Age Groups")
        print("4. Survival by Family Size")
        print("e. Exit Phase 1")
        print("m. Main Menu")
        choice = input("Enter choice: ")

        if choice == "1":
            labels=[]
            survived_counts=[]
            nonsurvived_counts=[]
            for cls in sorted(df['Pclass'].unique()):
                survived = df[df['Pclass']==cls]['Survived'].sum()
                nonsurvived = len(df[df['Pclass']==cls]) - survived
                pct = survived/(survived+nonsurvived)*100
                print(f"{cls}st Class {make_bar(pct)} {pct:.1f}% (Survived: {survived}, Non-survived: {nonsurvived})")
                labels.append(f"{cls}st")
                survived_counts.append(survived)
                nonsurvived_counts.append(nonsurvived)
            plot_phase1_counts(labels, survived_counts, nonsurvived_counts, "Survival by Class")

        elif choice == "2":
            men = df[df['Sex']==1]
            women = df[df['Sex']==0]
            children = df[df['Age']<16]
            groups = [('Men', men), ('Women', women), ('Children', children)]
            labels=[]
            survived_counts=[]
            nonsurvived_counts=[]
            for label, group in groups:
                survived = group['Survived'].sum()
                nonsurvived = len(group)-survived
                pct = survived/(survived+nonsurvived)*100
                print(f"{label:<8} {make_bar(pct)} {pct:.1f}% (Survived: {survived}, Non-survived: {nonsurvived})")
                labels.append(label)
                survived_counts.append(survived)
                nonsurvived_counts.append(nonsurvived)
            plot_phase1_counts(labels, survived_counts, nonsurvived_counts, "Survival by Sex & Age")

        elif choice == "3":
            children = df[df['Age']<16]
            adults = df[(df['Age']>=16)&(df['Age']<60)]
            seniors = df[df['Age']>=60]
            groups = [('Children', children), ('Adults', adults), ('Seniors', seniors)]
            labels=[]
            survived_counts=[]
            nonsurvived_counts=[]
            for label, group in groups:
                survived = group['Survived'].sum()
                nonsurvived = len(group)-survived
                pct = survived/(survived+nonsurvived)*100
                print(f"{label:<8} {make_bar(pct)} {pct:.1f}% (Survived: {survived}, Non-survived: {nonsurvived})")
                labels.append(label)
                survived_counts.append(survived)
                nonsurvived_counts.append(nonsurvived)
            plot_phase1_counts(labels, survived_counts, nonsurvived_counts, "Survival by Age Groups")

        elif choice == "4":
            df['FamilySize'] = df['SibSp'] + df['Parch']
            family_bins = [0,1,2,3,5,10]
            labels = ['0','1','2','3-4','5+']
            survived_counts=[]
            nonsurvived_counts=[]
            for i in range(len(family_bins)-1):
                group = df[(df['FamilySize']>=family_bins[i]) & (df['FamilySize']<family_bins[i+1])]
                survived = group['Survived'].sum()
                nonsurvived = len(group)-survived
                pct = survived/(survived+nonsurvived)*100 if len(group)>0 else 0
                print(f"Family {labels[i]:<3} {make_bar(pct)} {pct:.1f}% (Survived: {survived}, Non-survived: {nonsurvived})")
                survived_counts.append(survived)
                nonsurvived_counts.append(nonsurvived)
            plot_phase1_counts(labels, survived_counts, nonsurvived_counts, "Survival by Family Size")

        elif choice=="e":
            return
        elif choice=="m":
            return "menu"
        else:
            print("Invalid choice.")

# ---------- Phase 2: What-If Simulation ----------
def simulate(df, rf, scenario):
    X = df[['Pclass','Sex','Age','SibSp','Parch','Fare','Embarked']].copy()
    if scenario==1:
        X['Pclass']=1
    elif scenario==2:
        X['Sex']=0
        X['Age'] = np.where(X['Age']<16, X['Age'],10)
    elif scenario==3:
        preds = rf.predict_proba(X)[:,1]*1.5
        return min(100,preds.mean()*100)
    elif scenario==4:
        X['Fare'] = X['Fare'].mean()
    elif scenario==5:
        X.loc[(X['Sex']==0)|(X['Age']<16),'Pclass']=1
    elif scenario==6:
        X['Pclass']=3
    elif scenario==7:
        X['Pclass']=1
        X['Fare']=X['Fare'].mean()
    elif scenario==8:  # VIP passengers
        top_fare = X['Fare'].quantile(0.75)
        X['Pclass'] = np.where(X['Fare']>=top_fare,1,3)
    preds = rf.predict(X)
    return preds.mean()*100

def plot_phase2(original, new):
    plt.figure(figsize=(5,4))
    labels = ['Original','New']
    values = [original, new]
    plt.bar(labels, values, color=['blue','orange'])
    plt.ylabel("Survival %")
    plt.title("Original vs New Survival")
    plt.ylim(0,100)
    for i,v in enumerate(values):
        plt.text(i,v+1,f"{v:.1f}%", ha='center')
    plt.show()

def phase2(df, rf, acc):
    original = df['Survived'].mean()*100
    while True:
        print("\n--- Phase 2: What-If Scenarios ---")
        print(f"Random Forest Accuracy: {acc*100:.2f}%")
        print("Which alternate world do you want to explore?\n")
        scenarios = [
            "All passengers 1st Class",
            "All Women & Children",
            "Lifeboats doubled",
            "Equalized fares",
            "Strict Women & Children First",
            "Crew left first",
            "Everyone works together",
            "VIP passengers prioritized"
        ]
        for i, s in enumerate(scenarios,1):
            print(f"{i}. {s}")
        print("e. Exit Phase 2\nm. Main Menu")
        choice = input("Enter choice: ")

        if choice in [str(i) for i in range(1,9)]:
            scenario=int(choice)
            new_survival = simulate(df.copy(), rf, scenario)
            pct = new_survival
            print(f"\nOriginal Survival: {make_bar(original)} {original:.1f}%")
            print(f"New Survival:      {make_bar(pct)} {pct:.1f}%")
            plot_phase2(original, new_survival)
        elif choice=="e":
            return
        elif choice=="m":
            return "menu"
        else:
            print("Invalid choice.")

# ---------- Main ----------
def main():
    df,X,y = load_data()
    lr, rf, lr_acc, rf_acc = train_models(X,y)
    while True:
        print("\n--- Titanic Survival Project ---")
        print("1. Phase 1: Normal Predictions")
        print("2. Phase 2: What-If Scenarios")
        print("3. Exit")
        choice = input("Enter: ")
        if choice=="1":
            res=phase1(df, lr, lr_acc)
            if res=="menu": continue
        elif choice=="2":
            res=phase2(df, rf, rf_acc)
            if res=="menu": continue
        elif choice=="3":
            print("Exiting... Goodbye!")
            break
        else:
            print("Invalid choice.")

if __name__=="__main__":
    main()
