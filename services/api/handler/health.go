package handler

import (
	"net/http"

	"github.com/gin-gonic/gin"
	"github.com/junx/recognition/api/storage"
)

func Health(c *gin.Context) {
	dbOK := storage.DB != nil && storage.DB.Ping() == nil
	mlURL := getEnv("ML_SERVICE_URL", "http://localhost:8000")

	c.JSON(http.StatusOK, gin.H{
		"status":   "ok",
		"database": map[string]bool{"connected": dbOK},
		"ml_url":   mlURL,
	})
}
