
from pyspark.sql import SparkSession

# Create a Spark session
spark = (
    SparkSession.builder
    .appName("BigData_DDoS_Detection")
    .master("local[*]")
    .getOrCreate()
)

# Display Spark information
print("Spark is working!")
print("Spark version:", spark.version)

# Create a small test dataset
data = [
    ("Device_1", 120, "Normal"),
    ("Device_2", 450, "Attack"),
    ("Device_3", 200, "Normal"),
]

columns = ["device", "traffic", "label"]

df = spark.createDataFrame(data, columns)

# Display the dataset
df.show()

# Stop Spark
spark.stop()
