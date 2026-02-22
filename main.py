import os
from flask import Flask, request, jsonify, render_template
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, sha2, lit, lower

# ---------------- ENV ----------------
os.environ["JAVA_HOME"] = "C:\\Program Files\\Java\\jdk-17"
os.environ["HADOOP_HOME"] = "C:\\hadoop"
os.environ["SPARK_LOCAL_DIRS"] = "C:\\tmp"

app = Flask(__name__)

# ---------------- SPARK ----------------
spark = SparkSession.builder \
    .master("local[*]") \
    .appName("PrivacyApp") \
    .config("spark.driver.host", "127.0.0.1") \
    .getOrCreate()

print("✅ Spark Initialized")

# ---------------- LOAD CSV ----------------
df = spark.read.csv(
    "data/privacy_preserving_healthcare_10000_records.csv",
    header=True,
    inferSchema=True
)

print("✅ Dataset Loaded")

# ---------------- PRIVACY ----------------
df = df.withColumn(
    "patient_id_hashed",
    sha2(col("patient_id").cast("string"), 256)
).drop("patient_id")

df = df.withColumn("patient_name", lit("REDACTED")) \
       .withColumn("phone_number", lit("REDACTED")) \
       .withColumn("email", lit("REDACTED")) \
       .withColumn("insurance_id", lit("REDACTED"))

# ---------------- ROUTES ----------------
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/query", methods=["POST"])
def query():
    try:

        data = request.get_json()

        if not data:
            return jsonify({"count": 0})

        disease = data.get("disease","").strip().lower()

        if disease == "":
            return jsonify({"count": 0})

        count = df.filter(
            lower(col("diagnosis")) == disease
        ).count()

        return jsonify({"count": count})

    except Exception as e:
        print("ERROR :", e)
        return jsonify({"count": 0})


# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True)


    