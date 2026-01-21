"""
Privacy Preservation in Apache Spark Big Data using AI Assistants
Batch 109 | Department of AIML | Malla Reddy University
"""

# -----------------------------
# Environment & Imports
# -----------------------------
import os
import random
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, sha2, lit, udf
from pyspark.sql.types import DoubleType

# -----------------------------
# Java Setup (Windows)
# -----------------------------
os.environ["JAVA_HOME"] = "C:\\Program Files\\Java\\jdk-17"
os.environ["PATH"] = os.environ["JAVA_HOME"] + "\\bin;" + os.environ["PATH"]

# -----------------------------
# Spark Session
# -----------------------------
spark = SparkSession.builder \
    .appName("Privacy Preserving AI Assistant") \
    .config("spark.driver.memory", "4g") \
    .getOrCreate()

print("✅ Spark Initialized")

# -----------------------------
# Load Dataset
# -----------------------------
df = spark.read.csv(
    "data/privacy_preserving_healthcare_10000_records.csv",
    header=True,
    inferSchema=True
)

print("✅ Dataset Loaded")

# -----------------------------
# STEP 1: Privacy Preservation
# -----------------------------

# a) Hash Patient ID
df = df.withColumn(
    "patient_id_hashed",
    sha2(col("patient_id").cast("string"), 256)
).drop("patient_id")

# b) Mask PII
df = df.withColumn("patient_name", lit("REDACTED")) \
       .withColumn("phone_number", lit("REDACTED")) \
       .withColumn("email", lit("REDACTED")) \
       .withColumn("insurance_id", lit("REDACTED"))

# c) Differential Privacy on Age
def add_noise(val):
    if val is None:
        return None
    return round(val + random.uniform(-0.5, 0.5), 2)

noise_udf = udf(add_noise, DoubleType())

if "age" in df.columns:
    df = df.withColumn("age_privacy", noise_udf(col("age"))) \
           .drop("age")

# -----------------------------
# STEP 2: AI Assistant (CAG + RAG)
# -----------------------------
def ai_query(query, df):
    print(f"\n🧠 AI Assistant interpreting query: '{query}'")
    q = query.lower()

    # -------- Intent Detection (CAG) --------
    if any(w in q for w in ["how many", "count", "number", "sum"]):
        intent = "count"
    elif any(w in q for w in ["average", "mean"]):
        intent = "average"
    else:
        intent = None

    # -------- Disease Detection --------
    diseases = ["diabetes", "asthma", "heart disease", "depression"]
    detected_disease = None
    for d in diseases:
        if d in q:
            detected_disease = d.title()
            break

    # -------- Outcome Detection --------
    outcome = None
    if "critical" in q:
        outcome = "Critical"
    elif "stable" in q:
        outcome = "Stable"
    elif "recovered" in q:
        outcome = "Recovered"

    # -------- Privacy Enforcement --------
    if any(w in q for w in ["name", "email", "phone", "address", "list patients"]):
        print("❌ Access Denied: Patient-level data is privacy protected")
        return

    # -------- RAG (Spark Retrieval) --------

    # 1️⃣ Disease Count (Allowed: Aggregated only)
    if intent == "count" and detected_disease:
        count = df.filter(col("diagnosis") == detected_disease).count()
        print(f"✅ Answer: {count} patients are suffering from {detected_disease}")

    # 2️⃣ Outcome Count
    elif intent == "count" and outcome:
        count = df.filter(col("outcome") == outcome).count()
        print(f"✅ Answer: {count} patients have {outcome} outcome")

    # 3️⃣ Average Age (Privacy Preserved)
        # 3️⃣ Average Age (Privacy Preserved)
    elif intent == "average" and "age" in q:
        temp_df = df

        # Filter by disease if mentioned
        if detected_disease:
            temp_df = temp_df.filter(col("diagnosis") == detected_disease)

        # Filter by gender if mentioned
        if "female" in q:
            temp_df = temp_df.filter(col("gender") == "Female")
        elif "male" in q:
            temp_df = temp_df.filter(col("gender") == "Male")

        temp_df.selectExpr("avg(age_privacy) as average_age").show()



    # 4️⃣ Fallback
    else:
        print("⚠️ I can answer only privacy-safe analytical questions.")
        

# -----------------------------
# STEP 3: Interactive Chat
# -----------------------------
print("\n🤖 Privacy-Preserving AI Assistant Ready")
print("Ask questions related to the healthcare dataset")
print("Type 'exit' to quit\n")

while True:
    user_input = input("You: ")

    if user_input.lower() in ["exit", "quit"]:
        print("AI Assistant: Goodbye!")
        break

    ai_query(user_input, df)

spark.stop()
print("🚀 Application Stopped Safely")
