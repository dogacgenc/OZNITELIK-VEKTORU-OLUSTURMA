/*
  ROI oznitelik vektoru olusturma ve benzerlik olcumu - C++17
  Kutuphanesiz: g++ -std=c++17 -O2 oznitelik_vektoru.cpp -o oznitelik
  Ornek deney: ./oznitelik
  Kendi P6 PPM resminiz:
  ./oznitelik resim.ppm x1 y1 w1 h1 x2 y2 w2 h2
  PNG/JPG/BMP icin istege bagli OpenCV:
  g++ -std=c++17 -O2 -DUSE_OPENCV oznitelik_vektoru.cpp -o oznitelik $(pkg-config --cflags --libs opencv4)
  Her ROI 128x128 boyutuna getirilir; dosyalar sonuclar/ klasorune yazilir.
*/
#include <algorithm>
#include <array>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include <utility>
#ifdef USE_OPENCV
#include <opencv2/imgcodecs.hpp>
#endif

using namespace std;
namespace fs = std::filesystem;
constexpr int N=128, BINS=16, CELL=8, NB=9;
constexpr double PI=3.14159265358979323846;
using Vec=vector<double>;
using Pixel=array<uint8_t,3>; // RGB sirasi
struct Image {
    int w,h; vector<Pixel> pixels;
    Image(int W,int H):w(W),h(H),pixels(size_t(W)*H) {}
    Pixel& at(int x,int y){return pixels[size_t(y)*w+x];}
    const Pixel& at(int x,int y)const{return pixels[size_t(y)*w+x];}
};
struct ROI {int x,y,w,h;};
uint8_t toByte(double x){return static_cast<uint8_t>(clamp(lround(x),0L,255L));}
string token(istream& in){
    string s;
    while(in>>s){if(!s.empty() && s[0]=='#'){string line;getline(in,line);}else return s;}
    throw runtime_error("PPM basligi eksik");
}
Image readImage(const string& path){
#ifdef USE_OPENCV
    cv::Mat m=cv::imread(path,cv::IMREAD_COLOR);
    if(m.empty())throw runtime_error("Resim acilamadi: "+path);
    Image im(m.cols,m.rows);
    for(int y=0;y<m.rows;++y)for(int x=0;x<m.cols;++x){
        auto p=m.at<cv::Vec3b>(y,x); im.at(x,y)={p[2],p[1],p[0]};
    }
    return im;
#else
    ifstream f(path,ios::binary);
    if(!f || token(f)!="P6")throw runtime_error("8 bit P6 PPM bekleniyor; gerekirse USE_OPENCV kullanin");
    int w=stoi(token(f)),h=stoi(token(f)),maxval=stoi(token(f));
    if(w<=0||h<=0||maxval!=255||1LL*w*h>100000000)
        throw runtime_error("Gecersiz PPM boyutu veya maksimum deger");
    char separator;
    if(!f.get(separator)||!isspace(static_cast<unsigned char>(separator)))throw runtime_error("PPM ayiraci eksik");
    if(separator=='\r'&&f.peek()=='\n')f.get();
    Image im(w,h);
    for(auto& p:im.pixels)if(!f.read(reinterpret_cast<char*>(p.data()),3))
        throw runtime_error("PPM piksel verisi eksik");
    return im;
#endif
}
void saveImage(const fs::path& path,const Image& im){
    ofstream f(path,ios::binary); f<<"P6\n"<<im.w<<" "<<im.h<<"\n255\n";
    for(const auto& p:im.pixels)f.write(reinterpret_cast<const char*>(p.data()),3);
    if(!f)throw runtime_error("Resim yazilamadi");
}
// Test icin ayni resimde iki benzer, bir farkli desen.
Image demo(){
    Image im(448,176); fill(im.pixels.begin(),im.pixels.end(),Pixel{32,40,48});
    for(int k=0;k<3;++k)for(int y=0;y<N;++y)for(int x=0;x<N;++x){
        int xx=x+(k==1?2:0), yy=y;
        double t=0.72*sin(2*PI*xx/24.0)+0.28*cos(2*PI*yy/19.0);
        double r=0,g=0,b=0;
        if(k<2){
            r=92+52*t; g=151+40*t; b=188+30*t;
            // Daireler: ayni renk, konum ve desen; B biraz kaydirilir.
            if((xx-38)*(xx-38)+(yy-40)*(yy-40)<19*19 ||
               (xx-91)*(xx-91)+(yy-88)*(yy-88)<23*23){
                r=216+22*t;g=122+25*t;b=49+16*t;
            }
            if(k==1){r+=5;g+=5;b+=5;}
        } else {
            bool checker=((x/16+y/16)%2)==0;
            double q=22*sin(2*PI*(x+y)/18.0);
            r=(checker?170:55)+q;g=(checker?59:192)+q;b=(checker?192:62)+q;
        }
        im.at(16+k*144+x,24+y)={toByte(r),toByte(g),toByte(b)};
    }
    return im;
}
// ROI sinir kontrolu ve en yakin komsu ile sabit boyuta donusturme.
Image cropResize(const Image& im,ROI a){
    if(a.x<0||a.y<0||a.w<=0||a.h<=0||
       1LL*a.x+a.w>im.w||1LL*a.y+a.h>im.h)
        throw runtime_error("ROI resim sinirlarinin disinda");
    Image p(N,N);
    for(int y=0;y<N;++y)for(int x=0;x<N;++x)
        p.at(x,y)=im.at(a.x+int(1LL*x*a.w/N),a.y+int(1LL*y*a.h/N));
    return p;
}
void l1(Vec& v){double s=accumulate(v.begin(),v.end(),0.0);if(s>0)for(double& x:v)x/=s;}
void l2(Vec& v){double s=sqrt(inner_product(v.begin(),v.end(),v.begin(),0.0));if(s>1e-12)for(double& x:v)x/=s;}
Vec gray(const Image& im){
    Vec g;g.reserve(im.pixels.size());
    for(const Pixel& p:im.pixels)g.push_back(0.299*p[0]+0.587*p[1]+0.114*p[2]);
    return g;
}
// Madde 1: kanal basina 16 sele, R-G-B sirasi, 48 eleman.
Vec colorHistogram(const Image& im){
    Vec f(3*BINS,0);
    for(auto p:im.pixels)for(int c=0;c<3;++c)++f[c*BINS+p[c]*BINS/256];
    l1(f);return f;
}
// Madde 2a: 8 komsulu LBP, sol ustten saat yonunde bit 0..7.
Vec lbpHistogram(const Vec& g){
    constexpr int dx[8]={-1,0,1,1,1,0,-1,-1},dy[8]={-1,-1,-1,0,1,1,1,0};
    Vec h(256,0);
    for(int y=1;y<N-1;++y)for(int x=1;x<N-1;++x){
        int code=0;
        for(int k=0;k<8;++k)
            if(g[(y+dy[k])*N+x+dx[k]]>=g[y*N+x])code|=1<<k;
        ++h[code];
    }
    l1(h);return h;
}
// Madde 2b: HOG, 8x8 hucre, 9 yon, 2x2 hucreli blok,
// 1 hucre adim, L2-Hys. Yonler 0..180 derece; iki seleye dogrusal oy.
Vec hog(const Vec& g){
    constexpr int C=N/CELL;
    Vec hist(C*C*NB,0), out; out.reserve((C-1)*(C-1)*4*NB);
    for(int y=1;y<N-1;++y)for(int x=1;x<N-1;++x){
        double gx=g[y*N+x+1]-g[y*N+x-1];
        double gy=g[(y+1)*N+x]-g[(y-1)*N+x];
        double mag=hypot(gx,gy),theta=atan2(gy,gx)*180/PI;
        if(theta<0)theta+=180;
        if(theta>=180)theta-=180;
        double u=theta*NB/180.0;
        int j=int(floor(u));double frac=u-j;
        int base=((y/CELL)*C+x/CELL)*NB;
        hist[base+j%NB]+=mag*(1-frac);
        hist[base+(j+1)%NB]+=mag*frac;
    }
    for(int by=0;by<C-1;++by)for(int bx=0;bx<C-1;++bx){
        Vec block;
        for(int dy=0;dy<2;++dy)for(int dx=0;dx<2;++dx){
            int p=((by+dy)*C+bx+dx)*NB;
            block.insert(block.end(),hist.begin()+p,hist.begin()+p+NB);
        }
        l2(block);
        for(double& v:block)v=min(v,0.2);
        l2(block);out.insert(out.end(),block.begin(),block.end());
    }
    return out;
}
// Madde 2c: renk momentleri: ortalama ve standart sapma, RGB, 6 eleman.
Vec colorMoments(const Image& im){
    Vec m(6,0);
    for(auto p:im.pixels)for(int c=0;c<3;++c){
        double v=p[c]/255.0; m[c]+=v;m[c+3]+=v*v;
    }
    double n=double(im.pixels.size());
    for(int c=0;c<3;++c){
        m[c]/=n;m[c+3]=sqrt(max(0.0,m[c+3]/n-m[c]*m[c]));
    }
    return m;
}
struct Features{Vec rgb,lbp,hogv,moments,all;};
Features extract(const Image& p){
    Vec g=gray(p);
    Features f{colorHistogram(p),lbpHistogram(g),hog(g),colorMoments(p),{}};
    // Her aileye esit agirlik: L2 normu 1, sonra 1/2 ile carp.
    for(Vec v:{f.rgb,f.lbp,f.hogv,f.moments}){
        l2(v); for(double t:v)f.all.push_back(0.5*t);
    }
    return f;
}
// Madde 3: hazir uzaklik fonksiyonu kullanmadan Oklid ve kosinus.
double euclidean(const Vec& a,const Vec& b){
    if(a.size()!=b.size()||a.empty())throw runtime_error("Vektor boyutlari uyusmuyor");
    double s=0;for(size_t i=0;i<a.size();++i){double d=a[i]-b[i];s+=d*d;}
    return sqrt(s);
}
double cosine(const Vec& a,const Vec& b){
    if(a.size()!=b.size()||a.empty())throw runtime_error("Vektor boyutlari uyusmuyor");
    double dot=0,aa=0,bb=0;
    for(size_t i=0;i<a.size();++i){dot+=a[i]*b[i];aa+=a[i]*a[i];bb+=b[i]*b[i];}
    if(aa<=1e-24||bb<=1e-24)throw runtime_error("Sifir vektor icin kosinus tanimsiz");
    return clamp(dot/sqrt(aa*bb),-1.0,1.0);
}
void saveVector(const fs::path& path,const Vec& f){
    ofstream out(path);out<<"indeks,deger\n"<<setprecision(12);
    for(size_t i=0;i<f.size();++i)out<<i<<","<<f[i]<<"\n";
    if(!out)throw runtime_error("Vektor yazilamadi");
}
void check(const Features& f){
    if(f.rgb.size()!=48||f.lbp.size()!=256||f.hogv.size()!=8100||
       f.moments.size()!=6||f.all.size()!=8410)throw runtime_error("Boyut kontrolu basarisiz");
    for(auto p:{&f.rgb,&f.lbp,&f.hogv,&f.moments,&f.all})
        for(double x:*p)if(!isfinite(x)||x<0)throw runtime_error("Gecersiz oznitelik");
    if(abs(accumulate(f.rgb.begin(),f.rgb.end(),0.0)-1)>1e-9||
       abs(accumulate(f.lbp.begin(),f.lbp.end(),0.0)-1)>1e-9)
        throw runtime_error("Histogram normalizasyon hatasi");
    if(euclidean(f.all,f.all)!=0||abs(cosine(f.all,f.all)-1)>1e-9)
        throw runtime_error("Oz benzerlik testi basarisiz");
}
int main(int argc,char** argv){
    try{
        if(argc!=1&&argc!=10)throw runtime_error("Kullanim: program [resim x1 y1 w1 h1 x2 y2 w2 h2]");
        Image im=argc==1?demo():readImage(argv[1]);
        vector<ROI> rois;
        if(argc==1)rois={{16,24,128,128},{160,24,128,128},{304,24,128,128}};
        else for(int i=2;i<10;i+=4)rois.push_back({stoi(argv[i]),stoi(argv[i+1]),stoi(argv[i+2]),stoi(argv[i+3])});
        fs::path dir="sonuclar";fs::create_directories(dir);
        saveImage(dir/"girdi.ppm",im);
        vector<Features> f;
        const vector<string> names={"A","B","C"};
        for(size_t i=0;i<rois.size();++i){
            Image p=cropResize(im,rois[i]);saveImage(dir/("ROI_"+names[i]+".ppm"),p);
            Features v=extract(p);check(v);
            saveVector(dir/(names[i]+"_RGB.csv"),v.rgb);
            saveVector(dir/(names[i]+"_LBP.csv"),v.lbp);
            saveVector(dir/(names[i]+"_HOG.csv"),v.hogv);
            saveVector(dir/(names[i]+"_Moment.csv"),v.moments);
            saveVector(dir/(names[i]+"_Birlesik.csv"),v.all);
            f.push_back(move(v));
        }
        ofstream out(dir/"benzerlik.csv");out<<"cift,oznitelik,oklid,kosinus\n"<<setprecision(10);
        cout<<fixed<<setprecision(6)<<"Boyutlar: RGB 48, LBP 256, HOG 8100, moment 6, birlesik 8410\n";
        for(size_t i=0;i<f.size();++i)for(size_t j=i;j<f.size();++j){
            string pair=names[i]+"-"+names[j];
            auto compare=[&](const string& n,const Vec& a,const Vec& b){
                double d=euclidean(a,b);
                out<<pair<<","<<n<<","<<d<<",";
                cout<<pair<<" "<<n<<" Oklid="<<d;
                try{double s=cosine(a,b);out<<s;cout<<" Kosinus="<<s;}
                catch(const runtime_error&){out<<"NA";cout<<" Kosinus=tanimsiz";}
                out<<"\n";cout<<"\n";
            };
            compare("RGB",f[i].rgb,f[j].rgb);compare("LBP",f[i].lbp,f[j].lbp);
            compare("HOG",f[i].hogv,f[j].hogv);compare("Moment",f[i].moments,f[j].moments);
            compare("Birlesik",f[i].all,f[j].all);
        }
        if(!out)throw runtime_error("Sonuc tablosu yazilamadi");
        cout<<"Vektor boyutlari, histogram toplamlar ve oz benzerlik kontrolleri basarili.\n";
    }catch(const exception& e){cerr<<"Hata: "<<e.what()<<"\n";return 1;}
}
