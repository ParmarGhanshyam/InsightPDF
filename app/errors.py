class ApplicationError(Exception):
    status_code = 500

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class InvalidDocumentError(ApplicationError):
    status_code = 400


class PayloadTooLargeError(ApplicationError):
    status_code = 413


class UnsupportedDocumentError(ApplicationError):
    status_code = 415


class DocumentNotFoundError(ApplicationError):
    status_code = 404


class DuplicateDocumentError(ApplicationError):
    status_code = 409


class ConfigurationError(ApplicationError):
    status_code = 500


class ProviderError(ApplicationError):
    status_code = 502


class IndexCorruptError(ApplicationError):
    status_code = 500
