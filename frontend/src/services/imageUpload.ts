/** The API host rejects request bodies above 4.5 MB, so larger images are shrunk in the browser first. */
const MAX_BYTES = 4_000_000;
const MAX_WIDTH = 3072; // twice the width the model works at

export const ACCEPTED_IMAGES = 'image/png,image/jpeg,image/tiff,image/bmp,.png,.jpg,.jpeg,.tif,.tiff,.bmp';

export async function prepareUpload(file: File): Promise<File> {
  if (file.size <= MAX_BYTES) return file;

  let bitmap: ImageBitmap;
  try {
    bitmap = await createImageBitmap(file);
  } catch {
    throw new Error('This image is over 4 MB and your browser cannot shrink this format. Save it as JPG or PNG and try again.');
  }
  const scale = Math.min(1, MAX_WIDTH / bitmap.width);
  const canvas = document.createElement('canvas');
  canvas.width = Math.round(bitmap.width * scale);
  canvas.height = Math.round(bitmap.height * scale);
  canvas.getContext('2d')!.drawImage(bitmap, 0, 0, canvas.width, canvas.height);
  bitmap.close();

  for (const quality of [0.95, 0.85, 0.7]) {
    const blob = await new Promise<Blob | null>((resolve) => canvas.toBlob(resolve, 'image/jpeg', quality));
    if (blob && blob.size <= MAX_BYTES) return new File([blob], file.name, { type: 'image/jpeg' });
  }
  throw new Error('This image is too large. Use a file under 4 MB.');
}
