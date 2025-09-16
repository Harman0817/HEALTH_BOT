import re 
# re stand for regular expression , think of it as a text serach magnifying glass
# we use use re to find patterns in text , used to split text into words , to replace text and handle fuzzy matching 
import random
# random module is used to generate random numbers and make random choices , and act as tiny helper for variety in responses
import pandas as pd
# pandas is a powerful library for data manipulation and analysis , we use it to read and process csv files containing health data and gives us dataframe tools
#when we later save csv data , pandas will help us write data back to csv files and save datasets to memory 
import numpy as np
# numpy is a fundamental package for scientific computing in python , we use it for numerical operations and array manipulations
import csv
# csv module is used to read and write csv files , we use it to save and load data to and from csv files
from sklearn import preprocessing
# we use textual encoder to convert text data into numerical format that machine learning models can understand
from sklearn.ensemble import RandomForestClassifier
#random forrest is a versatile machine learning algorithm that can be used for both classification and regression tasks
# we use it to build a model that can predict health conditions based on user input symptoms

#why we chose it ? later in the project 
from sklearn.model_selection import train_test_split
#simple utlity to split our dataset into training and testing sets

from difflib import get_close_matches
#get_close_matches is a function that finds close matches of a word from a list of possibilities , useful for handling typos and misspellings in user input

import warnings
# warnings module is used to control the display of warning messages in python
warnings.filterwarnings("ignore", category = DeprecationWarning)
# we use this line to ignore deprecation warnings that may arise from using older versions of libraries or functions
#helps to maintain the console output clean and focused on relevant information



#--------------//////////////////////////---------------LOAD DATA------------///////////////////////-----------------------
training = pd.read_csv("Data/Training.csv")
testing = pd.read_csv("Data/Testing.csv")
#if files not found , python will return filenotfound error

#-----------clean duplicate column names---------
training.columns = training.columns.str.replace(r"\.\d+$", "" , regex = True)
testing.columns = testing.columns.str.replace(r"\.\d+$", "" , regex = True)
#what above both lines do is to remove any duplicate column names that may have been created during data loading process
# it uses regular expression to find and replace duplicate column names with a single instance of the name
#the regex pattern r"\.\d+$" matches any string that ends with a period followed by one or more digits
#the replace function then replaces the matched pattern with an empty string , effectively removing the duplicate column names
#this is a common practice when working with datasets that may have duplicate column names due to data loading issues or other reasons
#the reason it is important to clean duplicate column names is to ensure that the dataset is properly formatted and can be easily analyzed and manipulated
#if training data and later columns disagree on column names , it can lead to errors and inconsistencies in the analysis process
#print(type(training))
training = training.loc[: , ~training.columns.duplicated()]
testing = testing.loc[: , ~testing.columns.duplicated()]
#loc function is used to select rows and columns from a dataframe based on labels or boolean arrays
#in this case , we are using it to select all rows (:) and only the columns that are duplicated (training.columns.duplicated())
#the duplicated function returns a boolean array indicating whether each column name is duplicated or not
#it is done to ensure that the dataset is properly formatted and can be easily analyzed and manipulated
#it helps to avoid errors and inconsistencies in the analysis process that may arise from duplicate column names

#-------------features and labels-----------
cols = training.columns[:-1]
print(list(cols))
x = training[cols]
y = training["prognosis"]
#above three statements are used to extract features and labels from the training dataset
#cols is a variable that stores the names of all the columns in the training dataset except the last one
#x is a variable that stores the values of all the columns in the training dataset except the last one
#y is a variable that stores the values of the last column in the training dataset , which is the label column

#-----------encode target------------
le = preprocessing.LabelEncoder()
y = le.fit_transform(y)
#label encoder is a utility from sklearn that is used to convert categorical labels into numerical format
#it is done to make the labels compatible with machine learning algorithms that require numerical input
#fit_transform function is used to fit the label encoder to the labels and transform them into numerical format in a single step
#le is a variable that stores the label encoder object
#y is a variable that stores the encoded labels
#simple langauge : we are converting text labels into numbers so that our machine learning model can understand and work with them
#where le is the label encoder object that performs the conversion and y is the variable that stores the converted numerical labels

#-------train test split--------
x_train , x_test , y_train , y_test = train_test_split(x , y , test_size = 0.33 , random_state = 42)
#train_test_split is a utility from sklearn that is used to split a dataset into training and testing sets
#x is the feature set and y is the label set
#test_size is a parameter that specifies the proportion of the dataset to be used for testing
#random_state is a parameter that specifies the seed for the random number generator
#the output is a tuple containing the training and testing sets , with the training set containing 66% of the data and the testing set containing 33% of the data
#random_state is set to 42 , which means that the same random split will be used every time the code is run
#this is done to ensure that the results are consistent and repeatable
#simple langauge : we are splitting the dataset into training and testing sets so that we can train the model on the training set and evaluate its performance on the testing set
#----------model---------
model = RandomForestClassifier(n_estimators = 300 , random_state = 42)
#randomforestclassifier is a machine learning algorithm that is used for classification tasks
#n_estimators is a parameter that specifies the number of decision trees to be used in the random forest
#random_state is a parameter that specifies the seed for the random number generator
#seed is a number that is used to initialize the random number generator
#it is done to ensure that the same random numbers are generated every time the code is run
#this is done to ensure that the results are consistent and repeatable
#simple langauge : we are creating a random forest model that is used to predict the prognosis of a person based on their symptoms
model.fit(x_train , y_train)
#fit function is used to train the model on the training set
#x_train is the feature set for the training set and y_train is the label set for the training set
#simple langauge : we are teaching the model to learn the relationship between the symptoms and the prognosis
#so that it can make accurate predictions on new data
#model is a variable that stores the trained model
#x_train is a variable that stores the feature set for the training set
#y_train is a variable that stores the label set for the training set

#--------------//////////////////////////---------------DICTIONARIES------------///////////////////////-----------------------
severityDictionary = {}
#dictionary to store severity of symptoms
# we will use this dictionary to assign a severity score to each symptom based on its impact on health
# this will help us to prioritize symptoms and make better predictions about the user's health condition
description_list = {}
#dictionary to store description of diseases
# we will use this dictionary to provide detailed information about each disease to the user
precautionDictionary = {}
#dictionary to store precautionary measures for diseases
# we will use this dictionary to provide precautionary measures for each disease to the user
# this will help the user to take preventive measures and avoid getting sick
symptoms_dict = {symptom : idx for idx , symptom in enumerate(x)}
#dictionary to store symptoms and their corresponding index in the feature set
# we will use this dictionary to quickly look up the index of a symptom in the feature set
# this will help the model to make predictions more efficiently
#simple langauge : we are creating a dictionary that maps each symptom to its index in the feature set
#this will help the model to make predictions more efficiently

def getDescription():
    with open('MasterData/symptom_Description.csv') as csv_file:
        for row in csv.reader(csv_file):
            description_list[row[0]] = row[1]

#simple langauge : we are reading a csv file that contains descriptions of diseases and storing them in a dictionary
#this will help us to provide detailed information about each disease to the user

def getSeverityDict():
    with open('MasterData/symptom_severity.csv') as csv_file:
        for row in csv.reader(csv_file):
            try:
                severityDictionary[row[0]] = int(row[1])
            except:
                pass

#simple langauge : we are reading a csv file that contains severity scores for symptoms and storing them in a dictionary
#this will help us to prioritize symptoms and make better predictions about the user's health condition
#we used try n catch block to handle any errors that may arise during the conversion of severity scores to integers
#for example , if the severity score is not a valid integer , it will raise a valueerror
#instead of crashing the program , we simply skip that row and continue with the next one

def getPrecautionDict():
    with open('MasterData/symptom_precaution.csv') as csv_file:
        for row in csv.reader(csv_file):
            precautionDictionary[row[0]] = [row[1] , row[2] , row[3] , row[4]]

#simple langauge : we are reading a csv file that contains precautionary measures for diseases and storing them in a dictionary
#this will help us to provide precautionary measures for each disease to the user
#this will help the user to take preventive measures and avoid getting sick
# we are storing the precautionary measures as a list of strings for each disease
#this will help us to easily access and display the precautionary measures to the user

##--------------//////////////////////////---------------SYMPTOM EXTRACTOR------------///////////////////////-----------------------

#---------predefined symptoms mappings---------
#user might enter symptoms in various forms , like "high temperature" instead of "fever"
#to handle such cases , we create a predefined symptom mapping dictionary
symptom_synonyms = {
    # Fever / Temperature
    "fever": "high_fever",
    "high temperature": "high_fever",
    "temperature": "mild_fever",
    "feaver": "mild_fever",
    "feverish": "high_fever",
    "pyrexia": "high_fever",
    "low-grade fever": "mild_fever",
    "hot feeling": "high_fever",

    # Cough / Throat
    "cough": "cough",
    "coughing": "cough",
    "dry cough": "cough",
    "wet cough": "cough",
    "hacking cough": "cough",
    "chest cough": "cough",
    "sore throat": "sore_throat",
    "throat pain": "sore_throat",
    "throat irritation": "sore_throat",
    "pharyngitis": "sore_throat",
    "thorat pain": "sore_throat",
    "hoarse voice": "sore_throat",

    # Stomach / Digestive
    "stomach pain": "stomach_pain",
    "stomach ache": "stomach_pain",
    "belly pain": "stomach_pain",
    "tummy pain": "stomach_pain",
    "abdominal pain": "stomach_pain",
    "cramps": "stomach_pain",
    "bloating": "stomach_pain",
    "diarrhea": "diarrhea",
    "loose motions": "diarrhea",
    "frequent stools": "diarrhea",
    "watery stool": "diarrhea",
    "motions": "diarrhea",
    "constipation": "constipation",
    "hard stools": "constipation",
    "nausea": "nausea",
    "feeling nauseous": "nausea",
    "vomiting": "vomiting",
    "throwing up": "vomiting",

    # Muscle / Joint / Body Pain
    "body ache": "muscle_pain",
    "muscle ache": "muscle_pain",
    "muscle pain": "muscle_pain",
    "joint pain": "joint_pain",
    "back pain": "back_pain",
    "neck pain": "neck_pain",
    "headache": "headache",
    "migraine": "headache",
    "head throbbing": "headache",
    "cephalalgia": "headache",

    # Cold / Respiratory
    "cold": "chills",
    "chills": "chills",
    "shivering": "chills",
    "runny nose": "runny_nose",
    "nasal congestion": "runny_nose",
    "sneezing": "sneezing",
    "shortness of breath": "breathlessness",
    "breathing issues": "breathlessness",
    "difficulty breathing": "breathlessness",
    "wheezing": "breathlessness",

    # Fatigue / Weakness
    "tired": "fatigue",
    "fatigue": "fatigue",
    "exhaustion": "fatigue",
    "lethargy": "fatigue",
    "weakness": "fatigue",

    # Skin / Rashes
    "rash": "skin_rash",
    "skin rash": "skin_rash",
    "red spots": "skin_rash",
    "itching": "itching",
    "itchy skin": "itching",
    "nodal skin eruptions": "skin_rash",

    # Other Symptoms
    "loss of appetite": "loss_of_appetite",
    "weight loss": "weight_loss",
    "weight gain": "weight_gain",
    "sweating": "sweating",
    "night sweats": "sweating",
    "chest pain": "chest_pain",
    "palpitations": "chest_pain",
    "dizziness": "dizziness",
    "fainting": "dizziness",
    "anxiety": "anxiety",
    "depression": "depression",
    "confusion": "confusion",
    "memory loss": "confusion",
    "blurred vision": "blurred_vision",
    "eye pain": "eye_pain",
    "ear pain": "ear_pain",
    "hearing loss": "ear_pain",
}


def extract_symptoms(user_input , all_symptoms):
    extracted = []
    text = user_input.lower().replace("-" , " ")

    #1.synonym replacement
    for phrase , mapped in symptom_synonyms.items():
        if phrase in text:
            extracted.append(mapped)
    
    #2.extract match
    for symptom in all_symptoms:
        if symptom.replace("-", " ") in text:
            extracted.append(symptom)

    #.fuzzy match
    words = re.findall(r'\w+' , text)
    #words is a list of all the words in the user input
    for word in words:
        close = get_close_matches(word, [s.replace("_"," ") for s in all_symptoms], n=1, cutoff=0.8)

        #here , we are using the get_close_matches function to find close matches of the word in the list of all symptoms
        #n is the maximum number of close matches to return
        #cutoff is the similarity threshold for close matches

        if close:
            #if we find a close match , we add the corresponding symptom to the extracted list
            for sym in all_symptoms:
                if sym.replace("_" , " ") == close[0]:
                    #this line checks if the symptom in the all_symptoms list matches the close match found by get_close_matches
                    #if it matches , we add the symptom to the extracted list
                    extracted.append(sym)
    
    return list(set(extracted))
#simple langauge : we are creating a function that takes user input and a list of all symptoms as input
#the function extracts symptoms from the user input using three methods : synonym replacement , exact match , and fuzzy match
#the function returns a list of unique symptoms that were extracted from the user input
#what fuzzy match does is to find words in the user input that are similar to the symptoms in the list of all symptoms
#it uses the get_close_matches function from the difflib module to find close matches of a word from a list of possibilities
#it is useful for handling typos and misspellings in user input

#---------------//////////////////////////---------------PREDICTION------------///////////////////////-----------------------
def predict_disease(symptoms_list):
    #create input vector

    input_vector = np.zeros(len(symptoms_dict))
    #create a numpy array of zeros with the same length as the number of symptoms in the symptoms_dict
    for symptom in symptoms_list:
        #set the corresponding index in the input vector to 1
        input_vector[symptoms_dict[symptom]] = 1
    
    pred_prob = model.predict_proba([input_vector])[0]
    #predict the probability of each class using the trained model
    #model is the trained random forest model that we created in the previous step
    pred_class = np.argmax(pred_prob)
    #get the index of the class with the highest probability
    #np.argmax function returns the index of the maximum value in an array
    disease = le.inverse_transform([pred_class])[0]
    #convert the index back to the original class label using the label encoder
    confidence = round(pred_prob[pred_class]*100 , 2)
    #calculate the confidence level of the prediction as a percentage , we wrote 2 decimal places


    return disease , confidence , pred_prob
#simple langauge : we are creating a function that takes a list of symptoms as input
#the function predicts the disease that the user might have based on the symptoms they have entered
#the function returns the predicted disease , the confidence level of the prediction , and the probability distribution over the classes

#---------------//////////////////////////---------------EMPATHY QUOTES------------///////////////////////-----------------------
quotes = [
    "🌸 Health is wealth—nurture it daily.",
    "💪 Strong body, stronger mind.",
    "🌞 A walk outside is medicine for the soul.",
    "💧 Drink water, feel alive.",
    "🧘‍♀️ One breath at a time brings calm.",
    "🌱 Tiny habits grow into big change.",
    "🌊 Rest, reset, rise again.",
    "🏃‍♀️ Move today for a happier tomorrow.",
    "💖 Self-care fuels success.",
    "🌼 Joy is the best vitamin.",
    "🍎 Eat plants, feel vibrant.",
    "😌 Stress less, smile more.",
    "🌻 Sunshine is nature’s therapy.",
    "🛌 Sleep is self-respect.",
    "🍋 Fresh food, fresh mood.",
    "🌿 Nature heals quietly.",
    "⚡ Energy follows good choices.",
    "🎶 Music nourishes the spirit.",
    "🤍 Kindness lowers stress.",
    "☕ Savor the simple moments.",
    "🏞️ Breathe in the wild air.",
    "🕊️ Peace begins within you.",
    "🧡 Gratitude strengthens health.",
    "🥗 Colorful meals, colorful life.",
    "🌟 Healthy mind, healthy life.",
    "🎈 Light heart, light body.",
    "🚶‍♂️ Steps today, strength tomorrow.",
    "📖 Rest is part of the story.",
    "🍃 Calm is a form of strength.",
    "🧩 Balance brings happiness.",
    "🫶 Care for yourself first.",
    "💃 Dance for a joyful heart.",
    "🕯️ Slow down, shine bright.",
    "🍇 Nourish to flourish.",
    "🌬️ Exhale worry, inhale peace.",
    "🏝️ Take mini mental vacations.",
    "🚴‍♀️ Movement sparks energy.",
    "🫁 Deep breaths reset the mind.",
    "🌈 Wellness is a daily choice.",
    "🥾 Nature walks clear thoughts.",
    "💐 Be gentle with yourself.",
    "🧊 Cool mind, warm heart.",
    "🎨 Create for inner peace.",
    "🪷 Stillness restores strength.",
    "🕊️ Let go and grow.",
    "🌒 Evening calm is powerful.",
    "☀️ Morning light lifts mood.",
    "🥰 Self-love is lifelong care.",
    "🏔️ Fresh air fuels clarity.",
    "🍵 Warm tea, warm soul."
]

#---------------//////////////////////////---------------CHATBOT------------///////////////////////-----------------------
def chatbot():
    getSeverityDict()
    getDescription()
    getPrecautionDict()
    #we have loaded these 3 dictionaries to use later in the chatbot function 
    #getSeverityDict() is a function that loads the severity dictionary from a csv file
    #getDescription() is a function that loads the description dictionary from a csv file
    #getPrecautionDict() is a function that loads the precaution dictionary from a csv file


    print("HealthBot: Hello! I'm HealthBot, your personal health assistant. How can I help you today?")
    print("Please answer the following questions to help me understand your symptoms better.")

    #basic info
    name = input("HealthBot: What's your name? \nYou: ")
    age = input(f"HealthBot: Nice to meet you, {name}! How old are you? \nYou: ")
    gender = input("HealthBot: What’s your gender? \nYou: ")


    print("Let's get started! Please describe your symptoms in detail.")
    #initial symptoms
    symptoms_input = input("Describe your symptoms: (Eg : I have a headache) \nYou: ")
    symptoms_list = extract_symptoms(symptoms_input , cols)
    #extract_symptoms is a function that extracts symptoms from user input using predefined symptom mappings , exact match , and fuzzy match
    #symptoms_input is the user input string
    #cols is the list of all symptoms in the dataset

    if not symptoms_list:
        print("HealthBot: I'm sorry, I couldn't identify any symptoms from your description. Could you please rephrase or provide more details?")
        return

    print(f"HealthBot: Got it! You mentioned the following symptoms: {', '.join(symptoms_list)}")


    num_days = input("HealthBot: How many days have you been experiencing these symptoms? \nYou: ")
    severity_scale = input("HealthBot: On a scale of 1 to 10, how severe are your symptoms? (1 being mild and 10 being severe) \nYou: ")
    pre_exist = input("HealthBot: Do you have any pre-existing medical conditions? If yes, please specify. \nYou: ")
    lifetsyle = input("HealthBot: Can you describe your lifestyle? (e.g., diet, exercise, sleep patterns) \nYou: ")
    family_history = input("HealthBot: Is there any family history of similar symptoms or medical conditions? \nYou: ")

#-------------------////////////////-----------INITIAL PREDICTION------------///////////////////////-----------------------

    disease , confidence , pred_prob = predict_disease(symptoms_list)
    #predict_disease is a function that predicts the disease that the user might have based on the symptoms they have entered
    #symptoms_list is the list of symptoms entered by the user
    #the function returns the predicted disease , the confidence level of the prediction , and the probability distribution over the classes
#-------------------////////////////-----------GUIDED QUESTIONS (DISEASE SPECIFIC)------------///////////////////////-----------------------

    print(f"Let me ask you a few more questions related to {disease} to narrow down the possibilities ");
    disease_symptoms = list(training[training['prognosis'] == disease].iloc[0][:-1].index[
        training[training['prognosis'] == disease].iloc[0][:-1] == 1
    ])

    asked = 0
    for sym in disease_symptoms:
        if sym not in symptoms_list and asked < 8:
            ans = input(f"HealthBot: Are you experiencing {sym.replace('_', ' ')}? (yes/no) \nYou: ").strip().lower()
            if ans == "yes":
                symptoms_list.append(sym)
            asked += 1
    
#-------------------////////////////-----------FINAL PREDICTION------------///////////////////////-----------------------

    disease , confidence , pred_prob = predict_disease(symptoms_list)
    print(f"HealthBot: Based on the symptoms you've provided, I believe you might have {disease} with a confidence level of {confidence}%")
    print(f"HealthBot: Here's a brief description of {disease}: {description_list.get(disease, 'Description not available.')}")

    if disease in precautionDictionary:
        precautions = precautionDictionary[disease]
        print("HealthBot: Here are some precautionary measures you can take:")
        for idx, precaution in enumerate(precautions, 1):
            print(f"{idx}. {precaution}")
    
    #random empathy quote
    print(f"HealthBot: Remember, {random.choice(quotes)}")
    
    print("⚠️ This is a **prototype** and not a medical diagnosis. Consult a healthcare professional for an accurate diagnosis.")
    print("Thank you for using HealthBot. Stay healthy and take care!", name + "!")


#------run----
if __name__ == "__main__":
    chatbot()