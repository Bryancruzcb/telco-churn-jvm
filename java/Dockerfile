# ---- build stage: compile, fetch the real data, train a real model ----
FROM maven:3.9-eclipse-temurin-25 AS build
WORKDIR /app
COPY pom.xml .
COPY src ./src
COPY scripts ./scripts
RUN mvn -B -ntp clean package -DskipTests

# Pull the real 7,043-row IBM Telco dataset and train, so the image ships a
# real-data model (champion ~0.843 ROC-AUC) and serves instantly instead of
# training on a synthetic sample at first run. curl is only needed in this stage.
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && bash scripts/fetch_data.sh \
    && java -jar target/telco-churn-java.jar train

# ---- runtime stage: small JRE that just loads the baked-in model and serves ----
FROM eclipse-temurin:25-jre
WORKDIR /app
COPY --from=build /app/target/telco-churn-java.jar ./telco-churn-java.jar
COPY --from=build /app/models  ./models
COPY --from=build /app/reports ./reports

# Render / Cloud Run inject $PORT at runtime; the app binds to it (default 8080).
ENV PORT=8080
# Keep the JVM inside small free-tier memory limits.
ENV JAVA_TOOL_OPTIONS="-XX:MaxRAMPercentage=70.0"
EXPOSE 8080

# Model + metrics are baked in, so `serve` loads them and starts immediately.
ENTRYPOINT ["java", "-jar", "telco-churn-java.jar", "serve"]
