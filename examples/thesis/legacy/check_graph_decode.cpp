#include "surface/CheckGraphDecoding.h"
#include "core/BinaryMatrix.h"
#include <iostream>
// Decodes syndromes with check_graph::decodeMWPM (the legacy engine's matcher).
// stdin: m n, the m x n check matrix, T, then T syndromes; stdout: T corrections.
int main(){int m,n;std::cin>>m>>n;BinaryMatrix H(m,n);for(int r=0;r<m;++r)for(int c=0;c<n;++c){int v;std::cin>>v;H.set(r,c,v);}
auto g=check_graph::build(H);int T;std::cin>>T;std::vector<int> s(m);
while(T--){for(auto&x:s)std::cin>>x;auto c=check_graph::decodeMWPM(g,s,{});for(int i=0;i<n;++i)std::cout<<c[i]<<(i+1<n?' ':'\n');}}
