# ---- build stage: compile + package the fat jar ----
FROM maven:3.9-eclipse-temurin-25 AS build
WORKDIR /app
COPY pom.xml .
COPY src ./src
RUN mvn -B -ntp clean package -DskipTests

# ---- runtime stage: small JRE image that just runs the app ----
FROM eclipse-temurin:25-jre
WORKDIR /app
COPY --from=build /app/target/telco-churn-java.jar ./telco-churn-java.jar

# The web UI listens here (override with -e PORT=...).
EXPOSE 8080
ENV PORT=8080

# `serve` auto-trains a model on first run (a synthetic dataset if none is
# mounted). To train on the real data instead, mount it at /app/data, e.g.:
#   docker run -p 8080:8080 -v "$PWD/data:/app/data" telco-churn
ENTRYPOINT ["java", "-jar", "telco-churn-java.jar", "serve"]
