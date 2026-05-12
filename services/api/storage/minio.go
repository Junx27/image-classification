package storage

import (
	"bytes"
	"context"
	"database/sql"
	"fmt"
	"io"
	"net/http"
	"time"

	"github.com/minio/minio-go/v7"
	"github.com/minio/minio-go/v7/pkg/credentials"
)

var MinioClient *minio.Client
var BucketName string

func InitMinio() error {
	endpoint  := getEnv("MINIO_ENDPOINT", "localhost:9000")
	accessKey := getEnv("MINIO_ACCESS_KEY", "minioadmin")
	secretKey := getEnv("MINIO_SECRET_KEY", "minioadmin")
	BucketName = getEnv("MINIO_BUCKET", "detections")

	var err error
	MinioClient, err = minio.New(endpoint, &minio.Options{
		Creds:  credentials.NewStaticV4(accessKey, secretKey, ""),
		Secure: false,
	})
	if err != nil {
		return err
	}

	ctx := context.Background()
	exists, err := MinioClient.BucketExists(ctx, BucketName)
	if err != nil {
		return err
	}
	if !exists {
		if err = MinioClient.MakeBucket(ctx, BucketName, minio.MakeBucketOptions{}); err != nil {
			return err
		}
		// Set bucket policy public read
		policy := fmt.Sprintf(`{
			"Version":"2012-10-17",
			"Statement":[{
				"Effect":"Allow",
				"Principal":{"AWS":["*"]},
				"Action":["s3:GetObject"],
				"Resource":["arn:aws:s3:::%s/*"]
			}]
		}`, BucketName)
		MinioClient.SetBucketPolicy(ctx, BucketName, policy)
	}

	return nil
}

func UploadFromURL(ctx context.Context, imageURL, objectKey string) (string, error) {
	// Download gambar
	client := &http.Client{Timeout: 15 * time.Second}
	req, _ := http.NewRequestWithContext(ctx, "GET", imageURL, nil)
	req.Header.Set("User-Agent", "Mozilla/5.0")
	resp, err := client.Do(req)
	if err != nil {
		return "", fmt.Errorf("gagal download gambar: %w", err)
	}
	defer resp.Body.Close()

	data, err := io.ReadAll(resp.Body)
	if err != nil {
		return "", err
	}

	contentType := http.DetectContentType(data)
	_, err = MinioClient.PutObject(ctx, BucketName, objectKey, bytes.NewReader(data),
		int64(len(data)), minio.PutObjectOptions{ContentType: contentType})
	if err != nil {
		return "", fmt.Errorf("gagal upload ke minio: %w", err)
	}

	minioEndpoint := getEnv("MINIO_ENDPOINT", "localhost:9000")
	return fmt.Sprintf("http://%s/%s/%s", minioEndpoint, BucketName, objectKey), nil
}

func UploadBytes(ctx context.Context, data []byte, objectKey, contentType string) (string, error) {
	_, err := MinioClient.PutObject(ctx, BucketName, objectKey, bytes.NewReader(data),
		int64(len(data)), minio.PutObjectOptions{ContentType: contentType})
	if err != nil {
		return "", err
	}
	minioEndpoint := getEnv("MINIO_ENDPOINT", "localhost:9000")
	return fmt.Sprintf("http://%s/%s/%s", minioEndpoint, BucketName, objectKey), nil
}

func GetPresignedURL(ctx context.Context, objectKey string, expiry time.Duration) (string, error) {
	u, err := MinioClient.PresignedGetObject(ctx, BucketName, objectKey, expiry, nil)
	if err != nil {
		return "", err
	}
	return u.String(), nil
}

func DeleteObject(ctx context.Context, objectKey string) error {
	return MinioClient.RemoveObject(ctx, BucketName, objectKey, minio.RemoveObjectOptions{})
}

func ListObjects(ctx context.Context, prefix string) ([]minio.ObjectInfo, error) {
	var objects []minio.ObjectInfo
	for obj := range MinioClient.ListObjects(ctx, BucketName, minio.ListObjectsOptions{Prefix: prefix, Recursive: true}) {
		if obj.Err != nil {
			return nil, obj.Err
		}
		objects = append(objects, obj)
	}
	return objects, nil
}

func ObjectExists(ctx context.Context, objectKey string) bool {
	_, err := MinioClient.StatObject(ctx, BucketName, objectKey, minio.StatObjectOptions{})
	return err == nil
}

func GetObjectSize(ctx context.Context, objectKey string) (int64, error) {
	info, err := MinioClient.StatObject(ctx, BucketName, objectKey, minio.StatObjectOptions{})
	if err != nil {
		return 0, err
	}
	return info.Size, nil
}

func GetObject(ctx context.Context, objectKey string) ([]byte, error) {
	obj, err := MinioClient.GetObject(ctx, BucketName, objectKey, minio.GetObjectOptions{})
	if err != nil {
		return nil, err
	}
	defer obj.Close()
	return io.ReadAll(obj)
}

func CopyObject(ctx context.Context, srcKey, dstKey string) error {
	src := minio.CopySrcOptions{Bucket: BucketName, Object: srcKey}
	dst := minio.CopyDestOptions{Bucket: BucketName, Object: dstKey}
	_, err := MinioClient.CopyObject(ctx, dst, src)
	return err
}

func GetBucketSize(ctx context.Context) (int64, error) {
	var total int64
	for obj := range MinioClient.ListObjects(ctx, BucketName, minio.ListObjectsOptions{Recursive: true}) {
		if obj.Err != nil {
			return 0, obj.Err
		}
		total += obj.Size
	}
	return total, nil
}

func GetObjectURL(objectKey string) string {
	minioEndpoint := getEnv("MINIO_ENDPOINT", "localhost:9000")
	return fmt.Sprintf("http://%s/%s/%s", minioEndpoint, BucketName, objectKey)
}

func GetObjectInfo(ctx context.Context, objectKey string) (minio.ObjectInfo, error) {
	return MinioClient.StatObject(ctx, BucketName, objectKey, minio.StatObjectOptions{})
}

func SetBucketPolicy(ctx context.Context, policy string) error {
	return MinioClient.SetBucketPolicy(ctx, BucketName, policy)
}

func GetBucketPolicy(ctx context.Context) (string, error) {
	return MinioClient.GetBucketPolicy(ctx, BucketName)
}

func RemoveBucket(ctx context.Context) error {
	return MinioClient.RemoveBucket(ctx, BucketName)
}

func ListBuckets(ctx context.Context) ([]minio.BucketInfo, error) {
	return MinioClient.ListBuckets(ctx)
}

func BucketExists(ctx context.Context, bucketName string) (bool, error) {
	return MinioClient.BucketExists(ctx, bucketName)
}

func MakeBucket(ctx context.Context, bucketName string) error {
	return MinioClient.MakeBucket(ctx, bucketName, minio.MakeBucketOptions{})
}

func GetMinioClient() *minio.Client {
	return MinioClient
}

func GetBucketName() string {
	return BucketName
}

func SetBucketName(name string) {
	BucketName = name
}

func SetMinioClient(client *minio.Client) {
	MinioClient = client
}

func SetDB(db *sql.DB) {
	DB = db
}

func GetDB() *sql.DB {
	return DB
}

func CloseDB() error {
	if DB != nil {
		return DB.Close()
	}
	return nil
}

func CloseMinio() {
	// minio client tidak perlu di-close eksplisit
}

func Close() error {
	CloseMinio()
	return CloseDB()
}
