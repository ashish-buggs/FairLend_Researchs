import { clearCachedAccessToken } from './googleAuth';

export interface DriveFileItem {
  id: string;
  name: string;
  mimeType: string;
  modifiedTime?: string;
  size?: string;
  webViewLink?: string;
}

export class DriveAuthExpiredError extends Error {
  constructor() {
    super('Your Google Drive session expired. Please sign in again.');
    this.name = 'DriveAuthExpiredError';
  }
}

async function handleDriveResponse(res: Response): Promise<Response> {
  if (res.status === 401) {
    clearCachedAccessToken();
    throw new DriveAuthExpiredError();
  }
  if (!res.ok) {
    let message = `Google Drive request failed (${res.status}).`;
    try {
      const errJson = await res.json();
      if (errJson?.error?.message) {
        message = errJson.error.message;
      }
    } catch {
      // ignore JSON parse failure
    }
    throw new Error(message);
  }
  return res;
}

export async function listDriveFiles(
  accessToken: string,
  options: { query?: string; filterType?: 'all' | 'csv' | 'docs'; pageSize?: number } = {}
): Promise<DriveFileItem[]> {
  const clauses: string[] = ['trashed = false'];

  if (options.filterType === 'csv') {
    clauses.push(
      "(mimeType = 'text/csv' or mimeType = 'application/vnd.ms-excel' or name contains '.csv')"
    );
  } else if (options.filterType === 'docs') {
    clauses.push(
      "(mimeType = 'application/pdf' or mimeType = 'application/vnd.google-apps.document' or mimeType = 'application/msword' or mimeType = 'application/vnd.openxmlformats-officedocument.wordprocessingml.document' or name contains '.doc' or name contains '.pdf')"
    );
  }

  if (options.query && options.query.trim()) {
    const escaped = options.query.trim().replace(/'/g, "\\'");
    clauses.push(`name contains '${escaped}'`);
  }

  const params = new URLSearchParams({
    q: clauses.join(' and '),
    pageSize: String(options.pageSize ?? 25),
    orderBy: 'modifiedTime desc',
    fields: 'files(id, name, mimeType, modifiedTime, size, webViewLink)',
  });

  const res = await fetch(`https://www.googleapis.com/drive/v3/files?${params.toString()}`, {
    headers: {
      Authorization: `Bearer ${accessToken}`,
    },
  });

  await handleDriveResponse(res);
  const data = await res.json();
  return (data.files ?? []) as DriveFileItem[];
}

export async function downloadDriveFileText(accessToken: string, fileId: string): Promise<string> {
  const res = await fetch(
    `https://www.googleapis.com/drive/v3/files/${encodeURIComponent(fileId)}?alt=media`,
    {
      headers: {
        Authorization: `Bearer ${accessToken}`,
      },
    }
  );
  await handleDriveResponse(res);
  return await res.text();
}

export async function uploadMultipartToDrive(
  accessToken: string,
  params: {
    fileName: string;
    content: string | Blob;
    contentMimeType: string;
    targetDriveMimeType?: string;
    description?: string;
  }
): Promise<DriveFileItem> {
  const boundary = '-------FairLendResearchBoundary314159';
  const metadata: Record<string, string> = {
    name: params.fileName,
  };
  if (params.targetDriveMimeType) {
    metadata.mimeType = params.targetDriveMimeType;
  }
  if (params.description) {
    metadata.description = params.description;
  }

  const preamble =
    `--${boundary}\r\n` +
    `Content-Type: application/json; charset=UTF-8\r\n\r\n` +
    `${JSON.stringify(metadata)}\r\n` +
    `--${boundary}\r\n` +
    `Content-Type: ${params.contentMimeType}\r\n\r\n`;

  const closing = `\r\n--${boundary}--`;
  const body =
    params.content instanceof Blob
      ? new Blob([preamble, params.content, closing], {
          type: `multipart/related; boundary=${boundary}`,
        })
      : `${preamble}${params.content}${closing}`;

  const res = await fetch(
    'https://www.googleapis.com/upload/drive/v3/files?uploadType=multipart&fields=id,name,mimeType,modifiedTime,size,webViewLink',
    {
      method: 'POST',
      headers: {
        Authorization: `Bearer ${accessToken}`,
        'Content-Type': `multipart/related; boundary=${boundary}`,
      },
      body,
    }
  );

  await handleDriveResponse(res);
  return (await res.json()) as DriveFileItem;
}

export async function renameDriveFile(
  accessToken: string,
  fileId: string,
  newName: string
): Promise<DriveFileItem> {
  const res = await fetch(
    `https://www.googleapis.com/drive/v3/files/${encodeURIComponent(fileId)}?fields=id,name,mimeType,modifiedTime,size,webViewLink`,
    {
      method: 'PATCH',
      headers: {
        Authorization: `Bearer ${accessToken}`,
        'Content-Type': 'application/json',
      },
      body: JSON.stringify({ name: newName }),
    }
  );
  await handleDriveResponse(res);
  return (await res.json()) as DriveFileItem;
}

export async function deleteDriveFile(accessToken: string, fileId: string): Promise<void> {
  const res = await fetch(
    `https://www.googleapis.com/drive/v3/files/${encodeURIComponent(fileId)}`,
    {
      method: 'DELETE',
      headers: {
        Authorization: `Bearer ${accessToken}`,
      },
    }
  );
  await handleDriveResponse(res);
}
