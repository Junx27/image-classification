package storage

import (
	"database/sql"
	"fmt"
	"os"

	_ "github.com/lib/pq"
)

var DB *sql.DB

func InitPostgres() error {
	dsn := fmt.Sprintf(
		"host=%s port=%s user=%s password=%s dbname=%s sslmode=disable",
		getEnv("POSTGRES_HOST", "localhost"),
		getEnv("POSTGRES_PORT", "5432"),
		getEnv("POSTGRES_USER", "recognition"),
		getEnv("POSTGRES_PASSWORD", "recognition"),
		getEnv("POSTGRES_DB", "recognition"),
	)

	var err error
	DB, err = sql.Open("postgres", dsn)
	if err != nil {
		return err
	}

	if err = DB.Ping(); err != nil {
		return err
	}

	return migrate()
}

func migrate() error {
	_, err := DB.Exec(`
		CREATE TABLE IF NOT EXISTS detections (
			id           UUID PRIMARY KEY DEFAULT gen_random_uuid(),
			image_url    TEXT NOT NULL,
			storage_key  TEXT,
			label        TEXT NOT NULL,
			confidence   NUMERIC(5,2) NOT NULL,
			predictions  JSONB NOT NULL DEFAULT '[]',
			created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW()
		);
		CREATE INDEX IF NOT EXISTS idx_detections_created_at ON detections(created_at DESC);
		CREATE INDEX IF NOT EXISTS idx_detections_label ON detections(label);

		CREATE TABLE IF NOT EXISTS dataset_images (
			id           UUID PRIMARY KEY DEFAULT gen_random_uuid(),
			label        TEXT NOT NULL,
			source_url   TEXT NOT NULL,
			local_path   TEXT NOT NULL,
			storage_key  TEXT,
			created_at   TIMESTAMPTZ NOT NULL DEFAULT NOW()
		);
		CREATE INDEX IF NOT EXISTS idx_dataset_label ON dataset_images(label);
	`)
	return err
}

func getEnv(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}
