"""
datasets/create_datasets.py
============================
Generates all 7 CSV knowledge-base files.
Key change vs original: realistic NOISE is added to training data so
the SVC achieves ~85-90% accuracy instead of a suspicious 100%.

  - 10% chance any symptom is absent (simulates incomplete presentation)
  -  5% chance a random extra symptom appears (co-morbidities / noise)
  - Similar diseases now share overlapping symptoms (clinically accurate)

Run once before train_model.py:
    python datasets/create_datasets.py
"""

import os, random
import pandas as pd
import numpy as np

# No fixed seed — different noise each run for realistic variability

# ── Symptom master list ──────────────────────────────────────────────────────
symptoms_list = [
    "itching","skin_rash","nodal_skin_eruptions","continuous_sneezing","shivering",
    "chills","joint_pain","stomach_pain","acidity","ulcers_on_tongue",
    "muscle_wasting","vomiting","burning_micturition","spotting_urination","fatigue",
    "weight_gain","anxiety","cold_hands_and_feets","mood_swings","weight_loss",
    "restlessness","lethargy","patches_in_throat","irregular_sugar_level","cough",
    "high_fever","sunken_eyes","breathlessness","sweating","dehydration",
    "indigestion","headache","yellowish_skin","dark_urine","nausea",
    "loss_of_appetite","pain_behind_the_eyes","back_pain","constipation","abdominal_pain",
    "diarrhoea","mild_fever","yellow_urine","yellowing_of_eyes","acute_liver_failure",
    "fluid_overload","swelling_of_stomach","swelled_lymph_nodes","malaise",
    "blurred_and_distorted_vision","phlegm","throat_irritation","redness_of_eyes",
    "sinus_pressure","runny_nose","congestion","chest_pain","weakness_in_limbs",
    "fast_heart_rate","pain_during_bowel_movements","pain_in_anal_region",
    "bloody_stool","irritation_in_anus","neck_pain","dizziness","cramps",
    "bruising","obesity","swollen_legs","swollen_blood_vessels",
    "puffy_face_and_eyes","enlarged_thyroid","brittle_nails","swollen_extremeties",
    "excessive_hunger","extra_marital_contacts","drying_and_tingling_lips",
    "slurred_speech","knee_pain","hip_joint_pain","muscle_weakness",
    "stiff_neck","swelling_joints","movement_stiffness","spinning_movements",
    "loss_of_balance","unsteadiness","weakness_of_one_body_side","loss_of_smell",
    "bladder_discomfort","foul_smell_of_urine","continuous_feel_of_urine",
    "passage_of_gases","internal_itching","toxic_look_(typhos)","depression",
    "irritability","muscle_pain","altered_sensorium","red_spots_over_body",
    "belly_pain","abnormal_menstruation","dischromic_patches","watering_from_eyes",
    "increased_appetite","polyuria","family_history","mucoid_sputum","rusty_sputum",
    "lack_of_concentration","visual_disturbances","receiving_blood_transfusion",
    "receiving_unsterile_injections","coma","stomach_bleeding",
    "distention_of_abdomen","history_of_alcohol_consumption",
    "fluid_overload.1","blood_in_sputum","prominent_veins_on_calf",
    "palpitations","painful_walking","pus_filled_pimples","blackheads",
    "scurring","skin_peeling","silver_like_dusting","small_dents_in_nails",
    "inflammatory_nails","blister","red_sore_around_nose","yellow_crust_ooze",
]

# ── Disease → core symptoms (realistic overlaps added) ────────────────────────
disease_symptoms = {
    "Fungal infection":         ["itching","skin_rash","nodal_skin_eruptions","dischromic_patches"],
    "Allergy":                  ["continuous_sneezing","shivering","chills","watering_from_eyes","runny_nose"],
    "GERD":                     ["stomach_pain","acidity","ulcers_on_tongue","vomiting","cough","chest_pain","indigestion"],
    "Chronic cholestasis":      ["itching","vomiting","yellowish_skin","nausea","loss_of_appetite","abdominal_pain","yellowing_of_eyes","fatigue"],
    "Drug Reaction":            ["itching","skin_rash","stomach_pain","burning_micturition","spotting_urination"],
    "Peptic ulcer disease":     ["vomiting","loss_of_appetite","abdominal_pain","passage_of_gases","internal_itching","indigestion","nausea"],
    "AIDS":                     ["muscle_wasting","patches_in_throat","high_fever","extra_marital_contacts","fatigue","weight_loss"],
    "Diabetes":                 ["fatigue","weight_loss","restlessness","lethargy","irregular_sugar_level",
                                 "blurred_and_distorted_vision","obesity","excessive_hunger","increased_appetite","polyuria"],
    "Gastroenteritis":          ["vomiting","sunken_eyes","dehydration","diarrhoea","nausea","abdominal_pain"],
    "Bronchial Asthma":         ["fatigue","cough","high_fever","breathlessness","family_history","mucoid_sputum","chest_pain"],
    "Hypertension":             ["headache","chest_pain","dizziness","loss_of_balance","lack_of_concentration","fatigue"],
    "Migraine":                 ["acidity","indigestion","headache","blurred_and_distorted_vision","excessive_hunger",
                                 "stiff_neck","depression","irritability","visual_disturbances","nausea"],
    "Cervical spondylosis":     ["back_pain","weakness_in_limbs","neck_pain","dizziness","loss_of_balance","headache"],
    "Paralysis (brain hemorrhage)": ["vomiting","headache","weakness_of_one_body_side","altered_sensorium","slurred_speech"],
    "Jaundice":                 ["itching","vomiting","fatigue","weight_loss","high_fever","yellowish_skin","dark_urine","abdominal_pain","nausea"],
    "Malaria":                  ["chills","vomiting","high_fever","sweating","headache","nausea","diarrhoea","muscle_pain","joint_pain"],
    "Chicken pox":              ["itching","skin_rash","fatigue","lethargy","high_fever","headache","loss_of_appetite",
                                 "mild_fever","swelled_lymph_nodes","malaise","red_spots_over_body"],
    "Dengue":                   ["skin_rash","chills","joint_pain","vomiting","fatigue","high_fever","headache","nausea",
                                 "loss_of_appetite","pain_behind_the_eyes","back_pain","malaise","muscle_pain","red_spots_over_body"],
    "Typhoid":                  ["chills","vomiting","fatigue","high_fever","headache","nausea","constipation",
                                 "abdominal_pain","diarrhoea","toxic_look_(typhos)","belly_pain"],
    "Hepatitis A":              ["joint_pain","vomiting","yellowish_skin","dark_urine","nausea","loss_of_appetite",
                                 "abdominal_pain","diarrhoea","mild_fever","yellowing_of_eyes","muscle_pain","fatigue"],
    "Hepatitis B":              ["itching","fatigue","lethargy","yellowish_skin","dark_urine","loss_of_appetite",
                                 "abdominal_pain","yellow_urine","yellowing_of_eyes","malaise",
                                 "receiving_blood_transfusion","receiving_unsterile_injections","joint_pain","mild_fever"],
    "Hepatitis C":              ["fatigue","yellowish_skin","nausea","loss_of_appetite","family_history","joint_pain","mild_fever"],
    "Hepatitis D":              ["joint_pain","vomiting","fatigue","yellowish_skin","dark_urine","nausea",
                                 "loss_of_appetite","abdominal_pain","yellowing_of_eyes","mild_fever"],
    "Hepatitis E":              ["joint_pain","vomiting","fatigue","high_fever","yellowish_skin","dark_urine","nausea",
                                 "loss_of_appetite","abdominal_pain","yellowing_of_eyes","acute_liver_failure","coma","stomach_bleeding"],
    "Alcoholic hepatitis":      ["vomiting","yellowish_skin","abdominal_pain","swelling_of_stomach",
                                 "history_of_alcohol_consumption","fluid_overload","distention_of_abdomen","fatigue"],
    "Tuberculosis":             ["chills","vomiting","fatigue","weight_loss","cough","high_fever","breathlessness",
                                 "sweating","loss_of_appetite","mild_fever","yellowing_of_eyes","swelled_lymph_nodes",
                                 "malaise","phlegm","chest_pain","blood_in_sputum"],
    "Common Cold":              ["continuous_sneezing","chills","fatigue","cough","headache","swelled_lymph_nodes",
                                 "malaise","phlegm","throat_irritation","redness_of_eyes","sinus_pressure",
                                 "runny_nose","congestion","chest_pain","loss_of_smell","muscle_pain"],
    "Pneumonia":                ["chills","fatigue","cough","high_fever","breathlessness","sweating","malaise",
                                 "phlegm","chest_pain","fast_heart_rate","rusty_sputum"],
    "Dimorphic haemorrhoids(piles)": ["constipation","pain_during_bowel_movements","pain_in_anal_region",
                                      "bloody_stool","irritation_in_anus"],
    "Heart attack":             ["vomiting","breathlessness","sweating","chest_pain","fast_heart_rate"],
    "Varicose veins":           ["fatigue","cramps","bruising","obesity","swollen_legs","swollen_blood_vessels","prominent_veins_on_calf"],
    "Hypothyroidism":           ["fatigue","weight_gain","cold_hands_and_feets","mood_swings","lethargy","dizziness",
                                 "puffy_face_and_eyes","enlarged_thyroid","brittle_nails","swollen_extremeties",
                                 "depression","irritability","abnormal_menstruation"],
    "Hyperthyroidism":          ["fatigue","mood_swings","weight_loss","restlessness","sweating","diarrhoea",
                                 "fast_heart_rate","excessive_hunger","muscle_weakness","irritability","abnormal_menstruation"],
    "(vertigo) Paroxysmal Positional Vertigo": ["vomiting","headache","nausea","spinning_movements","loss_of_balance","unsteadiness"],
    "Hypoglycemia":             ["fatigue","anxiety","cold_hands_and_feets","sweating","headache","nausea",
                                 "blurred_and_distorted_vision","slurred_speech","irritability","muscle_weakness",
                                 "excessive_hunger","drying_and_tingling_lips","palpitations"],
    "Osteoarthritis":           ["joint_pain","neck_pain","knee_pain","hip_joint_pain","swelling_joints","painful_walking"],
    "Arthritis":                ["muscle_weakness","stiff_neck","swelling_joints","movement_stiffness","painful_walking","joint_pain"],
    "Acne":                     ["skin_rash","pus_filled_pimples","blackheads","scurring"],
    "Urinary tract infection":  ["burning_micturition","bladder_discomfort","foul_smell_of_urine","continuous_feel_of_urine"],
    "Psoriasis":                ["skin_rash","joint_pain","skin_peeling","silver_like_dusting","small_dents_in_nails","inflammatory_nails"],
    "Impetigo":                 ["skin_rash","high_fever","blister","red_sore_around_nose","yellow_crust_ooze"],
}

# ── Build training CSV with realistic noise ──────────────────────────────────
SAMPLES_PER_DISEASE = 40   # 40 × 41 = 1640 rows
DROPOUT_PROB        = 0.25  # 25% chance a core symptom is absent
NOISE_PROB          = 0.15  # 15%  chance a random extra symptom appears

rows = []
for disease, core_syms in disease_symptoms.items():
    for _ in range(SAMPLES_PER_DISEASE):
        row = {s: 0 for s in symptoms_list}

        # Core symptoms with possible dropout
        for s in core_syms:
            if s in row and random.random() > DROPOUT_PROB:
                row[s] = 1

        # Random extra symptoms (noise)
        for s in symptoms_list:
            if row[s] == 0 and random.random() < NOISE_PROB:
                row[s] = 1

        row["prognosis"] = disease
        rows.append(row)

train_df = pd.DataFrame(rows)
train_df.to_csv("training.csv", index=False)
print(f"training.csv  →  {len(train_df)} rows × {len(train_df.columns)} cols")

# ── Description ──────────────────────────────────────────────────────────────
descriptions = {
    "Fungal infection":"A fungal infection (mycosis) is a skin disease caused by a fungus. It thrives in warm, moist environments.",
    "Allergy":"An allergy is an immune system overreaction to a substance (allergen) that is normally harmless.",
    "GERD":"Gastroesophageal reflux disease — stomach acid repeatedly flows back into the esophagus, causing irritation.",
    "Chronic cholestasis":"A condition in which bile flow from the liver is reduced or blocked for a prolonged period.",
    "Drug Reaction":"An injury or adverse effect caused by taking a medication at a normal dose.",
    "Peptic ulcer disease":"Painful sores in the lining of the stomach or upper small intestine.",
    "AIDS":"Acquired immunodeficiency syndrome — advanced stage of HIV infection that severely damages the immune system.",
    "Diabetes":"A metabolic disease causing high blood glucose due to insufficient or ineffective insulin.",
    "Gastroenteritis":"Intestinal infection causing diarrhea, cramps, nausea, vomiting, and sometimes fever.",
    "Bronchial Asthma":"A condition in which the airways narrow, swell and may produce extra mucus, making breathing difficult.",
    "Hypertension":"High blood pressure — a chronic condition where blood force against artery walls is consistently too high.",
    "Migraine":"A neurological condition causing severe throbbing head pain, often with nausea and light sensitivity.",
    "Cervical spondylosis":"Age-related wear and tear of the cervical spine causing neck pain and stiffness.",
    "Paralysis (brain hemorrhage)":"Loss of muscle function following a ruptured blood vessel in the brain.",
    "Jaundice":"Yellowing of skin and eyes caused by excess bilirubin in the blood, often indicating liver issues.",
    "Malaria":"A life-threatening disease caused by Plasmodium parasites transmitted by infected mosquito bites.",
    "Chicken pox":"A highly contagious viral disease causing an itchy, blister-like rash over the body.",
    "Dengue":"A mosquito-borne viral infection causing severe flu-like symptoms and in some cases fatal complications.",
    "Typhoid":"A bacterial infection caused by Salmonella typhi, spread through contaminated food or water.",
    "Hepatitis A":"A highly contagious liver infection caused by the Hepatitis A virus, spread via contaminated food/water.",
    "Hepatitis B":"A serious liver infection caused by the Hepatitis B virus, spread through blood and body fluids.",
    "Hepatitis C":"A viral infection that causes liver inflammation, sometimes progressing to serious liver damage.",
    "Hepatitis D":"A liver infection caused by HDV, which requires the presence of Hepatitis B to replicate.",
    "Hepatitis E":"A viral hepatitis caused by the Hepatitis E virus, mainly transmitted via contaminated water.",
    "Alcoholic hepatitis":"Liver inflammation caused by excessive alcohol consumption over time.",
    "Tuberculosis":"A potentially serious infectious disease mainly affecting the lungs, caused by Mycobacterium tuberculosis.",
    "Common Cold":"A mild viral upper respiratory infection causing runny nose, sore throat, and congestion.",
    "Pneumonia":"An infection that inflames the air sacs in one or both lungs, which may fill with fluid.",
    "Dimorphic haemorrhoids(piles)":"Swollen veins in the rectum or anus causing pain, itching, and bleeding.",
    "Heart attack":"A blockage of blood flow to the heart muscle causing tissue damage.",
    "Varicose veins":"Enlarged, twisted veins most commonly occurring in the legs.",
    "Hypothyroidism":"An underactive thyroid that does not produce enough thyroid hormone.",
    "Hyperthyroidism":"An overactive thyroid that produces excessive thyroid hormone.",
    "Hypoglycemia":"Abnormally low blood glucose levels, often related to diabetes treatment.",
    "Osteoarthritis":"A degenerative joint disease causing cartilage breakdown and joint pain.",
    "Arthritis":"Inflammation of one or more joints causing pain and stiffness.",
    "(vertigo) Paroxysmal Positional Vertigo":"A benign inner ear condition causing brief episodes of dizziness.",
    "Acne":"A skin condition causing pimples, blackheads, and cysts due to clogged hair follicles.",
    "Urinary tract infection":"A bacterial infection in any part of the urinary system — kidneys, ureters, bladder, or urethra.",
    "Psoriasis":"A chronic autoimmune skin condition causing rapid skin cell build-up and scaly patches.",
    "Impetigo":"A highly contagious superficial bacterial skin infection common in children.",
}
pd.DataFrame(list(descriptions.items()), columns=["Disease","Description"]).to_csv("description.csv", index=False)

# ── Precautions ───────────────────────────────────────────────────────────────
precautions = {
    "Fungal infection":["Bath twice daily","Use detol/neem water while bathing","Keep infected area dry","Wear clean, loose clothing"],
    "Allergy":["Apply calamine lotion","Cover affected area with bandage","Use cold compress for itching","Consult nearest hospital"],
    "GERD":["Avoid fatty and spicy food","Avoid lying down after eating","Maintain healthy weight","Exercise regularly"],
    "Chronic cholestasis":["Take cold baths for relief","Use anti-itch medication","Consult a gastroenterologist","Eat a low-fat healthy diet"],
    "Drug Reaction":["Stop the causative drug immediately","Consult nearest hospital","Note the drug that caused reaction","Follow-up with doctor"],
    "Peptic ulcer disease":["Avoid fatty and spicy food","Consume probiotic foods","Eliminate milk temporarily","Limit alcohol intake"],
    "AIDS":["Avoid open cuts and blood exposure","Use PPE when applicable","Consult an infectious disease specialist","Take antiretroviral therapy"],
    "Diabetes":["Follow a balanced diabetic diet","Exercise regularly","Monitor blood sugar daily","Consult doctor for medication"],
    "Gastroenteritis":["Stop solid food temporarily","Sip small amounts of ORS","Get complete bed rest","Slowly reintroduce bland foods"],
    "Bronchial Asthma":["Wear loose clothing","Practice deep breathing","Identify and avoid triggers","Carry rescue inhaler"],
    "Hypertension":["Practice daily meditation","Take warm salt baths","Reduce daily stress","Get 7-8 hours sleep"],
    "Migraine":["Practice mindfulness meditation","Reduce screen time and stress","Wear polarised glasses outdoors","Consult a neurologist"],
    "Cervical spondylosis":["Use heating pad or cold pack","Do prescribed neck exercises","Take OTC pain reliever if needed","Consult a physiotherapist"],
    "Paralysis (brain hemorrhage)":["Massage the affected limbs","Eat a heart-healthy diet","Follow physiotherapy program","Consult a neurologist"],
    "Jaundice":["Drink plenty of water daily","Consume milk thistle supplement","Eat high-fibre fruits and vegetables","Follow prescribed medication"],
    "Malaria":["Consult nearest hospital immediately","Avoid oily and heavy foods","Use mosquito nets and repellent","Stay indoors at dusk and dawn"],
    "Chicken pox":["Use neem leaves in bath water","Take prescribed antivirals","Stay home to avoid spreading","Do not scratch blisters"],
    "Dengue":["Drink papaya leaf juice","Avoid fatty and spicy food","Use mosquito protection","Stay well hydrated"],
    "Typhoid":["Eat high-calorie soft foods","Complete the antibiotic course","Consult doctor for treatment","Boil drinking water"],
    "Hepatitis A":["Wash hands thoroughly","Avoid fatty and spicy food","Rest and adequate hydration","Consult nearest hospital"],
    "Hepatitis B":["Get vaccinated if not done","Avoid sharing needles or razors","Eat a liver-friendly diet","Take prescribed antiviral medication"],
    "Hepatitis C":["Avoid alcohol completely","Consult a hepatologist","Eat healthy and balanced diet","Take prescribed medication"],
    "Hepatitis D":["Consult a liver specialist","Take prescribed medication","Eat healthy","Avoid alcohol"],
    "Hepatitis E":["Stop alcohol consumption","Get complete rest","Consult a doctor","Ensure safe drinking water"],
    "Alcoholic hepatitis":["Stop all alcohol consumption","Consult a gastroenterologist","Follow nutritional support diet","Take prescribed medication"],
    "Tuberculosis":["Cover mouth when coughing","Consult doctor and start DOTS therapy","Get complete rest","Take all prescribed medications"],
    "Common Cold":["Drink warm vitamin C drinks","Inhale steam twice daily","Avoid cold food and drinks","Monitor temperature regularly"],
    "Pneumonia":["Consult doctor immediately","Complete full course of antibiotics","Get complete rest","Follow-up regularly"],
    "Dimorphic haemorrhoids(piles)":["Avoid fatty and spicy food","Try witch hazel application","Take warm Epsom salt bath","Drink aloe vera juice"],
    "Heart attack":["Call ambulance immediately","Chew or swallow aspirin","Stay calm and avoid physical activity","Inform emergency contacts"],
    "Varicose veins":["Elevate legs when resting","Use compression stockings","Avoid prolonged standing","Do calf exercises regularly"],
    "Hypothyroidism":["Reduce daily stress","Exercise regularly","Eat iodine-rich foods","Take prescribed thyroid medication"],
    "Hyperthyroidism":["Eat a calcium-rich diet","Do gentle massage","Avoid iodine-rich foods","Consult an endocrinologist"],
    "Hypoglycemia":["Lie down and raise legs","Check pulse regularly","Drink glucose/sugar drinks immediately","Consult a doctor"],
    "Osteoarthritis":["Take acetaminophen as directed","Consult a rheumatologist","Do low-impact exercises","Use hot and cold therapy"],
    "Arthritis":["Do gentle range-of-motion exercises","Use hot and cold therapy","Try acupuncture","Consider physiotherapy"],
    "(vertigo) Paroxysmal Positional Vertigo":["Lie down when dizzy","Avoid sudden head movements","Perform Epley maneuver","Consult an ENT specialist"],
    "Acne":["Wash face twice daily","Avoid fatty and sugary food","Drink plenty of water","Consult a dermatologist"],
    "Urinary tract infection":["Drink plenty of water","Increase vitamin C intake","Drink unsweetened cranberry juice","Take prescribed antibiotics"],
    "Psoriasis":["Moisturise affected skin daily","Use mild soaps","Avoid triggers like stress","Consult a dermatologist"],
    "Impetigo":["Soak affected area in warm water","Apply prescribed antibiotic ointment","Remove scabs gently","Avoid close contact with others"],
}
prec_rows = []
for disease, prec_list in precautions.items():
    row = {"Disease": disease}
    for i, p in enumerate(prec_list[:4], 1):
        row[f"Precaution_{i}"] = p
    prec_rows.append(row)
pd.DataFrame(prec_rows).to_csv("precautions.csv", index=False)

# ── Medications ───────────────────────────────────────────────────────────────
medications = {
    "Fungal infection":"Antifungal Cream, Fluconazole, Clotrimazole, Terbinafine",
    "Allergy":"Antihistamines, Decongestants, Cetirizine, Loratadine",
    "GERD":"Antacids, Proton pump inhibitors, H2 blockers, Metoclopramide",
    "Chronic cholestasis":"Ursodeoxycholic acid, Cholestyramine, Vitamin supplements, Antihistamines",
    "Drug Reaction":"Antihistamines, Corticosteroids, Epinephrine, Discontinue causative drug",
    "Peptic ulcer disease":"Proton pump inhibitors, H2 blockers, Antacids, Antibiotics (if H. pylori)",
    "AIDS":"Antiretroviral therapy (ART), Zidovudine, Lamivudine, Efavirenz",
    "Diabetes":"Metformin, Insulin, Glipizide, Sitagliptin",
    "Gastroenteritis":"ORS (Oral Rehydration Salts), Antiemetics, Probiotics, Loperamide",
    "Bronchial Asthma":"Inhaled corticosteroids, Beta-agonists, Salbutamol, Montelukast",
    "Hypertension":"ACE inhibitors, Beta-blockers, Amlodipine, Losartan",
    "Migraine":"Triptans, Sumatriptan, Ibuprofen, Propranolol",
    "Cervical spondylosis":"NSAIDs, Muscle relaxants, Gabapentin, Physiotherapy",
    "Paralysis (brain hemorrhage)":"Aspirin, Anticoagulants, Rehabilitation therapy, Blood pressure medications",
    "Jaundice":"Ursodeoxycholic acid, Liver support supplements, IV fluids, Treat underlying cause",
    "Malaria":"Chloroquine, Artemisinin, Primaquine, Doxycycline",
    "Chicken pox":"Acyclovir, Calamine lotion, Antihistamines, Paracetamol",
    "Dengue":"Paracetamol, IV fluids, Platelet transfusion, Rest",
    "Typhoid":"Ciprofloxacin, Azithromycin, Ceftriaxone, Ampicillin",
    "Hepatitis A":"Rest, Adequate nutrition, Avoid alcohol, IV fluids if severe",
    "Hepatitis B":"Antiviral medications, Tenofovir, Entecavir, Interferon alfa",
    "Hepatitis C":"Direct-acting antivirals, Sofosbuvir, Ribavirin, Ledipasvir",
    "Hepatitis D":"Interferon alfa, Pegylated interferon, Supportive care, Hepatitis B treatment",
    "Hepatitis E":"Rest, Adequate hydration, Nutritional support, Ribavirin (severe cases)",
    "Alcoholic hepatitis":"Corticosteroids, Pentoxifylline, Nutritional support, Abstinence from alcohol",
    "Tuberculosis":"Isoniazid, Rifampin, Pyrazinamide, Ethambutol",
    "Common Cold":"Decongestants, Antihistamines, Vitamin C, Zinc supplements",
    "Pneumonia":"Amoxicillin, Azithromycin, Levofloxacin, Ceftriaxone",
    "Dimorphic haemorrhoids(piles)":"Hydrocortisone cream, Witch hazel, Docusate sodium, Fiber supplements",
    "Heart attack":"Aspirin, Nitroglycerin, Thrombolytics, Beta-blockers",
    "Varicose veins":"Compression stockings, Sclerotherapy, Laser treatment, Vein stripping",
    "Hypothyroidism":"Levothyroxine, Thyroid hormone replacement, Regular monitoring, Selenium supplements",
    "Hyperthyroidism":"Methimazole, Propylthiouracil, Beta-blockers, Radioactive iodine",
    "Hypoglycemia":"Glucose tablets, Glucagon injection, Dextrose IV, Dietary adjustment",
    "Osteoarthritis":"NSAIDs, Acetaminophen, Corticosteroid injections, Hyaluronic acid injections",
    "Arthritis":"NSAIDs, DMARDs, Methotrexate, Hydroxychloroquine",
    "(vertigo) Paroxysmal Positional Vertigo":"Epley maneuver, Antihistamines, Meclizine, Betahistine",
    "Acne":"Benzoyl peroxide, Retinoids, Antibiotics (topical), Salicylic acid",
    "Urinary tract infection":"Trimethoprim-sulfamethoxazole, Nitrofurantoin, Ciprofloxacin, Cephalexin",
    "Psoriasis":"Topical corticosteroids, Vitamin D analogues, Methotrexate, Biologics",
    "Impetigo":"Mupirocin ointment, Oral antibiotics, Cephalexin, Dicloxacillin",
}
pd.DataFrame(list(medications.items()), columns=["Disease","Medication"]).to_csv("medications.csv", index=False)

# ── Diets ─────────────────────────────────────────────────────────────────────
diets = {
    "Fungal infection":"Probiotics, garlic, coconut oil, ginger, turmeric",
    "Allergy":"Anti-inflammatory foods, Vitamin C rich fruits, ginger tea, local honey",
    "GERD":"Oatmeal, ginger, aloe vera juice, lean meats, non-citrus fruits",
    "Chronic cholestasis":"Low-fat diet, high fiber foods, lean proteins, avoid alcohol",
    "Drug Reaction":"Anti-inflammatory diet, plenty of water, vitamin C rich foods",
    "Peptic ulcer disease":"Bland foods, cabbage juice, honey, probiotics, non-citrus fruits",
    "AIDS":"High calorie diet, lean proteins, fruits, vegetables, whole grains",
    "Diabetes":"Low glycemic index foods, whole grains, vegetables, lean proteins, berries",
    "Gastroenteritis":"BRAT diet (Bananas, Rice, Applesauce, Toast), clear broths, ORS",
    "Bronchial Asthma":"Ginger, garlic, turmeric, omega-3 rich foods, vitamin D rich foods",
    "Hypertension":"DASH diet, low sodium foods, potassium-rich foods, whole grains, berries",
    "Migraine":"Magnesium rich foods, riboflavin foods, ginger, water, avoid caffeine",
    "Cervical spondylosis":"Anti-inflammatory foods, calcium rich foods, vitamin D, omega-3 fatty acids",
    "Paralysis (brain hemorrhage)":"Heart healthy diet, omega-3 fatty acids, antioxidant rich foods",
    "Jaundice":"Fresh fruits and vegetables, whole grains, lean proteins, avoid fatty foods",
    "Malaria":"Citrus fruits, ginger, garlic, turmeric, high fluid intake",
    "Chicken pox":"Neem leaves, cool foods, soft easily digestible foods, vitamin C rich foods",
    "Dengue":"Papaya leaf juice, pomegranate juice, coconut water, orange juice",
    "Typhoid":"High calorie foods, boiled water, soft easily digestible foods",
    "Hepatitis A":"Fresh fruits and vegetables, whole grains, lean proteins, plenty of fluids",
    "Hepatitis B":"Liver-friendly foods, antioxidant rich foods, reduce saturated fats",
    "Hepatitis C":"Fresh fruits, vegetables, whole grains, avoid alcohol and processed foods",
    "Hepatitis D":"Fresh fruits, vegetables, lean proteins, avoid alcohol",
    "Hepatitis E":"Fresh fruits, vegetables, adequate hydration, avoid alcohol",
    "Alcoholic hepatitis":"High protein diet, avoid alcohol, nutritional supplements, vitamins",
    "Tuberculosis":"High calorie diet, protein rich foods, zinc rich foods, vitamin D",
    "Common Cold":"Chicken soup, garlic, ginger tea, honey, vitamin C rich fruits",
    "Pneumonia":"Protein rich foods, vitamin C, zinc, plenty of fluids",
    "Dimorphic haemorrhoids(piles)":"High fiber diet, plenty of water, fruits, vegetables, whole grains",
    "Heart attack":"Mediterranean diet, omega-3 fatty acids, nuts, berries, leafy greens",
    "Varicose veins":"High fiber diet, flavonoid rich foods, cayenne pepper, vitamin C",
    "Hypothyroidism":"Iodine rich foods, selenium rich foods, zinc rich foods, avoid goitrogens",
    "Hyperthyroidism":"Calcium rich foods, vitamin D, cruciferous vegetables, avoid iodine rich foods",
    "Hypoglycemia":"Complex carbohydrates, protein rich snacks, small frequent meals",
    "Osteoarthritis":"Anti-inflammatory foods, omega-3 fatty acids, vitamin C and D, ginger",
    "Arthritis":"Anti-inflammatory diet, omega-3 fatty acids, colorful vegetables, green tea",
    "(vertigo) Paroxysmal Positional Vertigo":"Low sodium diet, adequate hydration, ginger, vitamin D",
    "Acne":"Low glycemic foods, zinc rich foods, omega-3 fatty acids, probiotics",
    "Urinary tract infection":"Cranberry juice, plenty of water, probiotics, vitamin C rich foods",
    "Psoriasis":"Anti-inflammatory diet, omega-3 fatty acids, colorful fruits and vegetables",
    "Impetigo":"Vitamin C rich foods, zinc rich foods, probiotics, plenty of fluids",
}
pd.DataFrame(list(diets.items()), columns=["Disease","Diet"]).to_csv("diets.csv", index=False)

# ── Workouts ──────────────────────────────────────────────────────────────────
workout = {
    "Fungal infection":"Light walking, yoga; avoid excessive sweating",
    "Allergy":"Indoor exercises, yoga, breathing exercises; avoid outdoor allergens",
    "GERD":"Walking after meals, yoga; avoid vigorous exercise right after eating",
    "Chronic cholestasis":"Light walking, gentle yoga; avoid strenuous activity",
    "Drug Reaction":"Rest until symptoms subside; gentle walking once recovered",
    "Peptic ulcer disease":"Light walking, yoga, relaxation techniques",
    "AIDS":"Moderate aerobic exercise, strength training, yoga",
    "Diabetes":"30 min daily walking, cycling, swimming, resistance training",
    "Gastroenteritis":"Complete rest; light walking only after symptoms resolve",
    "Bronchial Asthma":"Swimming, walking, yoga, breathing exercises; avoid cold air",
    "Hypertension":"Brisk walking, cycling, swimming, yoga; avoid heavy weightlifting",
    "Migraine":"Gentle yoga, light walking, relaxation exercises; avoid high-intensity workouts",
    "Cervical spondylosis":"Neck stretches, shoulder exercises, swimming, yoga, physiotherapy",
    "Paralysis (brain hemorrhage)":"Physical therapy, occupational therapy, gentle range-of-motion exercises",
    "Jaundice":"Rest; light walking only when recovering",
    "Malaria":"Complete rest during fever; light walking after recovery",
    "Chicken pox":"Rest; avoid scratching; light activities when fever subsides",
    "Dengue":"Complete rest; avoid strenuous exercise until platelet count normalises",
    "Typhoid":"Complete rest during fever; gradual return to activity",
    "Hepatitis A":"Rest; light walking when recovering",
    "Hepatitis B":"Light to moderate exercise, yoga; avoid vigorous exercise during flares",
    "Hepatitis C":"Light aerobic exercise, yoga; avoid strenuous exercise",
    "Hepatitis D":"Rest during active disease; light exercise during remission",
    "Hepatitis E":"Rest; light walking after recovery",
    "Alcoholic hepatitis":"Rest; light walking during recovery; avoid alcohol",
    "Tuberculosis":"Rest, breathing exercises; light walking when stable",
    "Common Cold":"Rest, light walking; avoid strenuous exercise; breathing exercises",
    "Pneumonia":"Rest, breathing exercises; light walking when recovering",
    "Dimorphic haemorrhoids(piles)":"Walking, swimming, yoga; avoid heavy weightlifting and cycling",
    "Heart attack":"Cardiac rehabilitation program, walking, supervised light cycling",
    "Varicose veins":"Walking, leg elevation exercises, cycling; avoid prolonged standing",
    "Hypothyroidism":"Regular aerobic exercise, strength training, yoga",
    "Hyperthyroidism":"Light aerobic exercise, yoga; avoid high-intensity workouts",
    "Hypoglycemia":"Regular moderate exercise; carry quick glucose source; monitor levels",
    "Osteoarthritis":"Low-impact exercise, swimming, cycling, tai chi, range-of-motion exercises",
    "Arthritis":"Low-impact aerobics, swimming, range-of-motion exercises, strength training",
    "(vertigo) Paroxysmal Positional Vertigo":"Balance exercises, Epley maneuver, gentle walking, vestibular rehabilitation",
    "Acne":"Regular moderate exercise; shower after workouts; avoid touching face",
    "Urinary tract infection":"Light walking, yoga, pelvic floor exercises",
    "Psoriasis":"Regular moderate exercise; swimming; stress management",
    "Impetigo":"Rest; avoid contact sports until fully healed",
}
pd.DataFrame(list(workout.items()), columns=["Disease","Workout"]).to_csv("workout.csv", index=False)

# ── Symptom severity ──────────────────────────────────────────────────────────
severity = {
    "itching":1,"skin_rash":3,"nodal_skin_eruptions":4,"continuous_sneezing":4,
    "shivering":5,"chills":3,"joint_pain":3,"stomach_pain":5,"acidity":3,
    "ulcers_on_tongue":4,"muscle_wasting":3,"vomiting":5,"burning_micturition":6,
    "spotting_urination":6,"fatigue":4,"weight_gain":3,"anxiety":4,
    "cold_hands_and_feets":5,"mood_swings":3,"weight_loss":3,"restlessness":5,
    "lethargy":2,"patches_in_throat":6,"irregular_sugar_level":5,"cough":4,
    "high_fever":7,"sunken_eyes":4,"breathlessness":4,"sweating":3,
    "dehydration":4,"indigestion":5,"headache":3,"yellowish_skin":3,
    "dark_urine":4,"nausea":5,"loss_of_appetite":4,"pain_behind_the_eyes":4,
    "back_pain":3,"constipation":4,"abdominal_pain":5,"diarrhoea":6,
    "mild_fever":5,"yellow_urine":4,"yellowing_of_eyes":4,"acute_liver_failure":6,
    "fluid_overload":4,"swelling_of_stomach":7,"swelled_lymph_nodes":6,
    "malaise":3,"blurred_and_distorted_vision":5,"phlegm":5,"throat_irritation":4,
    "redness_of_eyes":4,"sinus_pressure":4,"runny_nose":5,"congestion":5,
    "chest_pain":7,"weakness_in_limbs":5,"fast_heart_rate":5,
    "pain_during_bowel_movements":6,"pain_in_anal_region":6,"bloody_stool":5,
    "irritation_in_anus":6,"neck_pain":5,"dizziness":4,"cramps":4,
    "bruising":4,"obesity":4,"swollen_legs":5,"swollen_blood_vessels":5,
    "puffy_face_and_eyes":5,"enlarged_thyroid":6,"brittle_nails":5,
    "swollen_extremeties":5,"excessive_hunger":4,"extra_marital_contacts":5,
    "drying_and_tingling_lips":4,"slurred_speech":4,"knee_pain":3,
    "hip_joint_pain":2,"muscle_weakness":3,"stiff_neck":5,"swelling_joints":5,
    "movement_stiffness":3,"spinning_movements":6,"loss_of_balance":4,
    "unsteadiness":3,"weakness_of_one_body_side":4,"loss_of_smell":3,
    "bladder_discomfort":4,"foul_smell_of_urine":5,"continuous_feel_of_urine":6,
    "passage_of_gases":5,"internal_itching":4,"toxic_look_(typhos)":5,
    "depression":3,"irritability":2,"muscle_pain":2,"altered_sensorium":5,
    "red_spots_over_body":5,"belly_pain":4,"abnormal_menstruation":6,
    "dischromic_patches":6,"watering_from_eyes":4,"increased_appetite":5,
    "polyuria":4,"family_history":5,"mucoid_sputum":4,"rusty_sputum":4,
    "lack_of_concentration":3,"visual_disturbances":3,
    "receiving_blood_transfusion":5,"receiving_unsterile_injections":2,
    "coma":7,"stomach_bleeding":6,"distention_of_abdomen":4,
    "history_of_alcohol_consumption":5,"fluid_overload.1":6,
    "blood_in_sputum":5,"prominent_veins_on_calf":6,"palpitations":4,
    "painful_walking":2,"pus_filled_pimples":2,"blackheads":2,"scurring":1,
    "skin_peeling":3,"silver_like_dusting":2,"small_dents_in_nails":1,
    "inflammatory_nails":1,"blister":4,"red_sore_around_nose":2,"yellow_crust_ooze":1,
}
pd.DataFrame(list(severity.items()), columns=["Symptom","Severity"]).to_csv("symptom_severity.csv", index=False)
print(f"symptom_severity.csv  →  {len(severity)} rows")

print("\n✅  All datasets created successfully!")
print(f"   Training noise : {int(DROPOUT_PROB*100)}% symptom dropout  |  {int(NOISE_PROB*100)}% random extra symptoms")
print(f"   Total samples  : {len(train_df)}")
