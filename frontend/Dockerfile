FROM node:20-alpine AS build
WORKDIR /app
COPY package*.json ./
RUN npm ci --silent
COPY . .
RUN npm run build

FROM nginx:1.27-alpine
COPY --from=build /app/dist /usr/share/nginx/html
# Pass VITE_API_URL at build time via --build-arg if needed
EXPOSE 80
CMD ["nginx", "-g", "daemon off;"]
