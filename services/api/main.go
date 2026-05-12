package main

import (
	"log"
	"os"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/junx/recognition/api/handler"
	"github.com/junx/recognition/api/storage"
)

func main() {
	// Retry koneksi DB (tunggu postgres ready)
	var err error
	for i := 0; i < 10; i++ {
		err = storage.InitPostgres()
		if err == nil {
			break
		}
		log.Printf("Menunggu PostgreSQL... (%d/10): %v", i+1, err)
		time.Sleep(3 * time.Second)
	}
	if err != nil {
		log.Fatalf("Gagal koneksi PostgreSQL: %v", err)
	}
	log.Println("PostgreSQL terhubung.")

	// Retry koneksi MinIO
	for i := 0; i < 10; i++ {
		err = storage.InitMinio()
		if err == nil {
			break
		}
		log.Printf("Menunggu MinIO... (%d/10): %v", i+1, err)
		time.Sleep(3 * time.Second)
	}
	if err != nil {
		log.Fatalf("Gagal koneksi MinIO: %v", err)
	}
	log.Println("MinIO terhubung.")

	r := gin.Default()

	// Health check
	r.GET("/health", handler.Health)

	// Detection endpoints
	r.POST("/detect/url", handler.DetectFromURL)
	r.GET("/detections", handler.ListDetections)
	r.GET("/detections/:id", handler.GetDetection)
	r.DELETE("/detections/:id", handler.DeleteDetection)

	// Dataset management
	r.POST("/dataset/upload", handler.UploadDatasetFromURL)
	r.GET("/dataset", handler.ListDataset)
	r.GET("/dataset/:label", handler.ListDatasetByLabel)
	r.DELETE("/dataset/:label/:filename", handler.DeleteDatasetImage)

	// Training
	r.POST("/train", handler.TriggerTraining)
	r.POST("/model/reload", handler.ReloadModel)

	port := os.Getenv("PORT")
	if port == "" {
		port = "8080"
	}

	log.Printf("Go API berjalan di port %s", port)
	if err := r.Run(":" + port); err != nil {
		log.Fatal(err)
	}
}
