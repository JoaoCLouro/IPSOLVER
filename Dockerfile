FROM maven:4.0.0-rc-7-eclipse-temurin-25-noble AS build
WORKDIR /build
COPY pom.xml .
RUN mvn dependency:resolve
COPY src ./src
RUN mvn clean package -DskipTests
# **pom.xml needs Shade plugin for this line**

FROM eclipse-temurin:25.0.4.1_1-jre-noble AS app
# Creates a user with no login permissions with id 10001 (10000 might be taken already)
RUN useradd --system --uid 10001 --no-create-home --shell /usr/sbin/nologin harness && mkdir -p /app /data && chown harness:harness /data
COPY --from=build /build/target/harness.jar /app/harness.jar
USER harness
WORKDIR /data
ENTRYPOINT ["java", "-XX:MaxRAMPercentage=60", "-jar", "/app/harness.jar"]
# Call harness function here
CMD ["<TO_SET_FUNCTION_NAME>"]

FROM maven:4.0.0-rc-7-eclipse-temurin-25-noble AS sandbox
# system update and dependency fetching
RUN apt-get update && apt-get install -y --no-install-recommends git curl && rm -rf /var/lib/apt/lists/*
# Requires a prefetch folder
COPY sandbox/prefetch/ /opt/prefetch/
RUN mvn -B -f /opt/prefetch/pom.xml -Dmaven.repo.local=/opt/m2-repo verify && chmod -R a+rX /opt/m2-repo
ENV MAVEN_ARGS="-B -o -Dmaven.repo.local=/opt/m2-repo"
ENV MAVEN_CONFIG=/tmp/.m2
COPY --from=build /build/target/harness.jar /app/harness.jar
EXPOSE 8080
ENTRYPOINT ["java", "-XX:MaxRAMPercentage=25", "-jar", "/app/harness.jar"]
# Call sandbox function here
CMD ["<TO_SET_FUNCTION_NAME>"]